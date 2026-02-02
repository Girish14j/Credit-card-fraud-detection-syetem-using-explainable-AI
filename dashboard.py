import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(page_title="Credit Card Fraud Detection Dashboard", layout="wide")

# Title
st.title("💳 Credit Card Fraud Detection Dashboard")

# Load dataset directly
@st.cache_data
def load_data():
    data = pd.read_csv("data/fraudTrain.csv")   # Make sure fraudTrain.csv is in the same folder
    return data

df = load_data()
st.success("✅ Dataset loaded successfully!")

# Display basic info
st.subheader("Dataset Overview")
st.write("Shape of dataset:", df.shape)
st.dataframe(df.head())

# Sidebar filters
st.sidebar.header("🔍 Filter Options")

# Allow user to filter by gender or category
gender_filter = st.sidebar.multiselect("Select Gender", options=df["gender"].unique(), default=df["gender"].unique())
category_filter = st.sidebar.multiselect("Select Category", options=df["category"].unique(), default=df["category"].unique())

# Apply filters
filtered_df = df[(df["gender"].isin(gender_filter)) & (df["category"].isin(category_filter))]

# Main content area
st.subheader("Filtered Data")
st.dataframe(filtered_df.head())

# Fraud distribution
st.subheader("Fraud vs Non-Fraud Transactions")
fraud_counts = filtered_df["is_fraud"].value_counts()
fig, ax = plt.subplots()
sns.barplot(x=fraud_counts.index, y=fraud_counts.values, palette="coolwarm", ax=ax)
ax.set_xlabel("Is Fraud")
ax.set_ylabel("Count")
ax.set_title("Fraud Distribution")
st.pyplot(fig)

# Category-wise fraud rate
st.subheader("Fraud Rate by Transaction Category")
category_fraud = filtered_df.groupby("category")["is_fraud"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(x=category_fraud.index, y=category_fraud.values, palette="viridis", ax=ax)
ax.set_ylabel("Fraud Rate")
ax.set_xlabel("Category")
ax.set_title("Fraud Rate by Transaction Category")
plt.xticks(rotation=45)
st.pyplot(fig)

# Transaction amount distribution
st.subheader("Transaction Amount Distribution")
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(filtered_df["amt"], bins=50, kde=True, ax=ax)
ax.set_xlabel("Transaction Amount")
ax.set_ylabel("Frequency")
ax.set_title("Transaction Amount Distribution")
st.pyplot(fig)

# Gender-wise fraud rate
st.subheader("Gender-wise Fraud Rate")
gender_fraud = filtered_df.groupby("gender")["is_fraud"].mean().sort_values(ascending=False)
fig, ax = plt.subplots()
sns.barplot(x=gender_fraud.index, y=gender_fraud.values, palette="mako", ax=ax)
ax.set_ylabel("Fraud Rate")
ax.set_xlabel("Gender")
ax.set_title("Fraud Rate by Gender")
st.pyplot(fig)

st.markdown("---")
st.caption("📊 Built with Streamlit | Data: Credit Card Fraud Dataset")
