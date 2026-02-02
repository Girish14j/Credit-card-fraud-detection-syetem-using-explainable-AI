import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import xgboost as xgb
import joblib
import os

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="💳 Fraud Detection Dashboard", layout="wide")
st.title("💳 Credit Card Fraud Detection Dashboard")
st.markdown("Analyze fraud risk and explore model insights powered by XGBoost + SHAP")

# ==============================
# LOAD MODEL
# ==============================
MODEL_PATH = "models/xgb_model.json"

if not os.path.exists(MODEL_PATH):
    st.error("⚠️ Model not found. Please run `main.py` first to train and save the model.")
    st.stop()

model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)
st.success("✅ Model loaded successfully!")

# ==============================
# SIDEBAR
# ==============================
st.sidebar.header("🔍 Fraud Prediction Input")

amt = st.sidebar.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)
hour = st.sidebar.slider("Transaction Hour", 0, 23, 12)
category = st.sidebar.selectbox("Transaction Category", ["shopping_pos", "food_dining", "gas_transport", "travel", "health_fitness", "misc_net"])
city_pop = st.sidebar.number_input("City Population", min_value=100, max_value=10000000, value=50000)
state = st.sidebar.number_input("State Code (numeric)", min_value=0, value=10)
gender = st.sidebar.selectbox("Gender", ["M", "F"])
unix_time = st.sidebar.number_input("Unix Time", value=1325376000)

# Encode categorical manually (as per training encoding)
gender_encoded = 1 if gender == "M" else 0
category_encoded = ["shopping_pos", "food_dining", "gas_transport", "travel", "health_fitness", "misc_net"].index(category)

input_data = np.array([[amt, category_encoded, hour, unix_time, city_pop, state, gender_encoded]])

if st.sidebar.button("🔮 Predict Fraud"):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1]
    st.sidebar.success(f"Fraud Probability: **{proba:.2%}**")
    if prediction == 1:
        st.error("⚠️ This transaction is likely FRAUDULENT.")
    else:
        st.success("✅ This transaction seems LEGITIMATE.")

# ==============================
# SHAP EXPLANATION
# ==============================
st.header("📊 Model Explainability (SHAP)")

try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)
    fig, ax = plt.subplots()
    shap.summary_plot(shap_values, input_data, plot_type="bar", show=False)
    st.pyplot(fig)
except Exception as e:
    st.warning(f"⚠️ Could not generate SHAP plot: {e}")

# ==============================
# DATA INSIGHTS
# ==============================
st.header("📈 Fraud Data Insights")

uploaded = st.file_uploader("Upload your fraudTrain.csv file to explore insights", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    if "is_fraud" in df.columns:
        fraud_by_category = df.groupby("category")["is_fraud"].mean().sort_values(ascending=False)
        st.subheader("Fraud Percentage by Category")
        st.bar_chart(fraud_by_category)

        df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
        df["hour"] = df["trans_date_trans_time"].dt.hour
        fraud_by_hour = df.groupby("hour")["is_fraud"].sum()
        st.subheader("Fraud Count by Transaction Hour")
        st.line_chart(fraud_by_hour)
    else:
        st.warning("⚠️ Uploaded file missing 'is_fraud' column.")
