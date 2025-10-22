import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# --- Load and preprocess data ---
file_path = "priceoye_specs.csv"
df = pd.read_csv(file_path)

# Drop unnecessary columns
if "url" in df.columns:
    df.drop(columns=["url"], inplace=True)

# --- Clean numeric fields ---
def extract_numeric(value):
    if isinstance(value, str):
        digits = ''.join(ch for ch in value if ch.isdigit() or ch == '.')
        return float(digits) if digits else np.nan
    return value

df["Capacity for buds"] = df["Capacity for buds"].apply(extract_numeric)
df["Capacity for Case"] = df["Capacity for Case"].apply(extract_numeric)

# --- Clean Bluetooth Version column properly ---
df["Bluetooth Version"] = (
    df["Bluetooth Version"]
    .astype(str)
    .str.extract(r'(\d+(\.\d+)?)')[0]
    .astype(float)
)

# Drop rows without price
df.dropna(subset=["current_price"], inplace=True)

# --- Encode categorical columns ---
label_encoders = {}
for col in df.columns:
    if df[col].dtype == "object" and col not in ["title"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# --- Split data ---
X = df.drop(["title", "current_price"], axis=1)
y = df["current_price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Train model ---
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)

# --- Streamlit App ---
st.set_page_config(page_title="🎧 Earbud Price Predictor", layout="centered")

st.title("🎧 Earbud Price & Model Predictor")
st.write(f"Mean Absolute Error of trained model: **Rs {mae:.2f}**")

st.markdown("---")

st.subheader("Enter Desired Earbud Features")

user_input = {}
for col in X.columns:
    if col in label_encoders:
        le = label_encoders[col]
        choice = st.selectbox(
            f"{col}",
            options=list(le.classes_),
            index=0
        )
        user_input[col] = le.transform([choice])[0]
    else:
        val = st.number_input(
            f"{col}",
            value=float(df[col].mean()) if not df[col].isna().all() else 0.0
        )
        user_input[col] = val

user_df = pd.DataFrame([user_input])

if st.button("🔍 Predict Best Earbud"):
    predicted_price = model.predict(user_df)[0]

    # Compute similarity distance
    distance = ((X - user_df.values) ** 2).sum(axis=1)
    df["distance"] = distance
    closest = df.loc[df["distance"].idxmin()]

    st.success("🎧 **Recommended Earbud Based on Your Input**")
    st.markdown(f"**Model:** {closest['title']}")
    st.markdown(f"**Predicted Price:** Rs {predicted_price:.0f}")
    st.markdown(f"**Actual Price of Closest Match:** Rs {closest['current_price']:.0f}")

    # Show details
    st.markdown("### 🧾 Specification Snapshot")
    st.dataframe(df.loc[df['title'] == closest['title']])

st.markdown("---")
st.caption("Developed by Kiran ✨")
