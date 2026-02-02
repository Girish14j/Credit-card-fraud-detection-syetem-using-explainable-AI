import streamlit as st
import pandas as pd
import plotly.express as px
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import numpy as np
import joblib
import os
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
from datetime import datetime

# ---------------------------------------------
# 🔹 Page Configuration
# ---------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection Dashboard",
    layout="wide",
    page_icon="💳"
)

st.title("💳 Credit Card Fraud Detection Dashboard")
st.markdown("Analyze fraud patterns and understand **why** a transaction was flagged using Explainable AI (SHAP).")

# ---------------------------------------------
# 🔹 Load Dataset
# ---------------------------------------------
data_path = os.path.join("data", "fraudTrain.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(data_path)

    # ✅ Convert timestamp (if available)
    if 'trans_date_trans_time' in df.columns:
        df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
        df["hour"] = df["trans_date_trans_time"].dt.hour
        df["day_of_week"] = df["trans_date_trans_time"].dt.day_name()
    elif 'Time' in df.columns:  # handle Unix time if available
        df["Readable_Time"] = df["Time"].apply(lambda x: datetime.fromtimestamp(x))
        df["hour"] = df["Readable_Time"].dt.hour
        df["day_of_week"] = df["Readable_Time"].dt.day_name()

    # ✅ Add age if dob is available
    if 'dob' in df.columns:
        df["dob"] = pd.to_datetime(df["dob"], errors="coerce")
        df["age"] = (pd.Timestamp("now") - df["dob"]).dt.days // 365

    return df

df = load_data()

st.sidebar.header("📁 Dataset Overview")
st.sidebar.write(f"**Rows:** {df.shape[0]} | **Columns:** {df.shape[1]}")

# ---------------------------------------------
# 🔹 Fraud Summary
# ---------------------------------------------
col1, col2, col3 = st.columns(3)
with col1:
    total_txn = len(df)
    st.metric("Total Transactions", f"{total_txn:,}")

with col2:
    total_frauds = df["is_fraud"].sum()
    st.metric("Fraud Cases", f"{total_frauds:,}")

with col3:
    fraud_percent = (total_frauds / total_txn) * 100
    st.metric("Fraud Percentage", f"{fraud_percent:.2f}%")

# ---------------------------------------------
# 🔹 Visual Analysis
# ---------------------------------------------
st.subheader("📊 Fraud Distribution Insights")
col1, col2 = st.columns(2)

with col1:
    category_fig = px.histogram(
        df, x="category", color="is_fraud", barmode="group",
        title="Fraud Count by Category", color_discrete_map={0: "blue", 1: "red"}
    )
    st.plotly_chart(category_fig, use_container_width=True)

with col2:
    gender_fig = px.histogram(
        df, x="gender", color="is_fraud", barmode="group",
        title="Fraud Count by Gender", color_discrete_map={0: "blue", 1: "red"}
    )
    st.plotly_chart(gender_fig, use_container_width=True)

# 💵 Transaction Amount Distribution
st.subheader("💵 Transaction Amount Distribution")
amt_fig = px.histogram(
    df, x="amt", color="is_fraud", nbins=50, barmode="overlay",
    title="Transaction Amount vs Fraud", color_discrete_map={0: "green", 1: "red"}
)
st.plotly_chart(amt_fig, use_container_width=True)

# ---------------------------------------------
# 🕒 Time-Based Fraud Patterns
# ---------------------------------------------
st.subheader("⏰ Time-Based Fraud Insights")

col1, col2 = st.columns(2)

# 1️⃣ Fraud by Hour
if 'hour' in df.columns:
    fig_hour = px.histogram(
        df, x='hour', color='is_fraud', barmode='group',
        title="Fraud Count by Hour of the Day", color_discrete_map={0: "blue", 1: "red"}
    )
    st.plotly_chart(fig_hour, use_container_width=True)

# 2️⃣ Fraud by Day of the Week
if 'day_of_week' in df.columns:
    fig_day = px.histogram(
        df, x='day_of_week', color='is_fraud', barmode='group',
        category_orders={"day_of_week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]},
        title="Fraud Count by Day of the Week", color_discrete_map={0: "blue", 1: "red"}
    )
    st.plotly_chart(fig_day, use_container_width=True)

# ---------------------------------------------
# 🧠 Model Training with SMOTE
# ---------------------------------------------
st.header("🧠 Model Training with SMOTE and XGBoost")

@st.cache_resource
def train_model_with_smote(df):
    X = df.select_dtypes(include=np.number).drop(columns=["is_fraud"], errors="ignore").fillna(0)
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    # XGBoost Model
    model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(X_train_smote, y_train_smote)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    return model, X_train_smote, X_test, y_test, y_pred, cm, acc, report

model, X_train_smote, X_test, y_test, y_pred, cm, acc, report = train_model_with_smote(df)

# ---------------------------------------------
# 📈 Model Performance
# ---------------------------------------------
st.subheader("📈 Model Performance After SMOTE")
col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", f"{acc*100:.2f}%")

with col2:
    st.metric("Fraud Recall (Detection Rate)", f"{report['1']['recall']*100:.2f}%")

# Confusion Matrix
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_cm)
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")
st.pyplot(fig_cm)

# ---------------------------------------------
# 🧩 Explainable AI (SHAP)
# ---------------------------------------------
st.header("🧩 Explainable AI: SHAP Model Interpretation")

explainer = shap.Explainer(model, X_test)
shap_values = explainer(X_test)

st.subheader("🔍 Analyze a Specific Transaction")
index = st.slider("Select transaction index to explain:", 0, len(X_test)-1, 0)
st.write("**Transaction Details:**")
st.write(df.iloc[index])

# Waterfall Plot
st.subheader("Feature Contributions for This Transaction")
fig, ax = plt.subplots(figsize=(8, 3))
shap.plots.waterfall(shap_values[index], show=False)
st.pyplot(fig, bbox_inches="tight")

# Global Summary Plot
st.subheader("🌍 Global Feature Importance (Overall Model Behavior)")
fig2, ax2 = plt.subplots(figsize=(8, 6))
shap.summary_plot(shap_values, X_test, show=False)
st.pyplot(fig2)

st.success("✅ Model trained successfully using SMOTE + XGBoost + SHAP explanations!")

# ---------------------------------------------
# 🧠 Insight Summary
# ---------------------------------------------
st.subheader("📖 Insights on Why Frauds Occur")
st.markdown("""
- 💰 **High Amount Transactions:** Fraudulent transactions often have significantly higher or lower amounts than usual.  
- 🌙 **Odd Hours:** Frauds peak during late-night or early-morning hours when user activity is minimal.  
- 🗓️ **Specific Days:** Fraudsters may target weekends or certain weekdays with lower monitoring.  
- 👤 **Demographic Patterns:** Certain categories, merchants, or demographics show slightly higher fraud rates.  
- ⚙️ **Behavioral Deviations:** Sudden change in transaction type, merchant, or amount often triggers fraud detection.
""")
