import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, auc
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap

print("XGBoost version:", xgb.__version__)  # should be >=1.7.6
print("SHAP version:", shap.__version__)


# ====================================================
# 1️⃣ DATA LOADING
# ====================================================
def load_data():
    candidates = [
        r"/kaggle/input/fraud-detection/fraudTrain.csv",
        r"c:\Users\girii\OneDrive\Desktop\credit card fraud\fraudTrain.csv",
        os.path.join(os.getcwd(), "data", "fraudTrain.csv"),
        os.path.join(os.getcwd(), "fraudTrain.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            print("✅ Using data file:", path)
            return pd.read_csv(path)
    raise FileNotFoundError("❌ fraudTrain.csv not found. Place it in the 'data' folder or update path list.")


# ====================================================
# 2️⃣ CLEANING & FEATURE ENGINEERING
# ====================================================
def clean_and_prepare(df):
    df = df.copy()
    print("\n🔹 Initial shape:", df.shape)

    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna('Unknown')
        else:
            df[c] = df[c].fillna(df[c].median())

    def is_date_like_series(s):
        vals = s.dropna().astype(str).head(30)
        parsed = pd.to_datetime(vals, errors='coerce', infer_datetime_format=True)
        return parsed.notna().mean() > 0.6

    date_cols = [c for c in df.columns if any(k in c.lower() for k in ['date', 'time', 'dob'])]
    date_cols = [c for c in date_cols if is_date_like_series(df[c])]

    print("🕒 Detected datetime columns:", date_cols)
    for col in date_cols:
        dt = pd.to_datetime(df[col], errors='coerce')
        df[col + "_year"] = dt.dt.year.fillna(0).astype(int)
        df[col + "_month"] = dt.dt.month.fillna(0).astype(int)
        df[col + "_day"] = dt.dt.day.fillna(0).astype(int)
        df[col + "_hour"] = dt.dt.hour.fillna(0).astype(int)
        df.drop(columns=[col], inplace=True)

    obj_cols = df.select_dtypes(include=['object']).columns.tolist()
    le = LabelEncoder()
    for c in obj_cols:
        df[c] = le.fit_transform(df[c].astype(str))

    print("🔹 Final shape after encoding:", df.shape)
    return df


# ====================================================
# 3️⃣ FEATURE & LABEL EXTRACTION
# ====================================================
def prepare_xy(df):
    possible_labels = ['is_fraud', 'isFraud', 'fraud', 'label', 'target', 'fraud_flag']
    label_col = next((c for c in df.columns if c.lower() in possible_labels), None)
    if not label_col:
        raise ValueError("❌ Label column not found. Check dataset columns.")
    print("🏷️ Label column:", label_col)

    Y = pd.to_numeric(df[label_col], errors='coerce').fillna(0).astype(int)
    X = df.drop(columns=[label_col])

    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        X = X.drop(columns=non_numeric)
        print("🧹 Dropped non-numeric columns:", non_numeric)

    return X, Y


# ====================================================
# 4️⃣ TRAIN MODEL (XGBoost + SMOTE)
# ====================================================
def train_model(X, Y):
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

    print("⚖️ Class balance before SMOTE:", np.bincount(y_train))
    print("⚖️ Class balance after SMOTE:", np.bincount(y_train_bal))

    model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='aucpr',
        learning_rate=0.05,
        max_depth=6,
        n_estimators=400,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(X_train_bal, y_train_bal)

    return model, X_test_scaled, y_test, scaler, X_test


# ====================================================
# 5️⃣ EVALUATE MODEL
# ====================================================
def evaluate_model(model, X_test, y_test):
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    roc = roc_auc_score(y_test, y_pred_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)

    print(f"ROC-AUC: {roc:.4f} | PR-AUC: {pr_auc:.4f}")
    return y_pred_proba


# ====================================================
# 6️⃣ EXPLAIN MODEL (SHAP)
# ====================================================
def explain_model(model, X_sample, X_df):
    print("\nGenerating SHAP explanations...")

    try:
        # Use booster for compatibility
        explainer = shap.TreeExplainer(model.get_booster())
        shap_values = explainer.shap_values(X_sample)

        if shap_values is None or len(shap_values) == 0:
            raise ValueError("Empty SHAP values detected.")

        plt.title("SHAP Feature Importance")
        shap.summary_plot(shap_values, X_df, plot_type="bar", show=False)
        os.makedirs("outputs", exist_ok=True)
        plt.savefig("outputs/shap_summary.png", bbox_inches='tight')
        plt.close()
        print("💡 SHAP summary saved to outputs/shap_summary.png")

    except Exception as e:
        print("⚠️ SHAP explanation failed:", e)
        print("Tip: Try upgrading SHAP and XGBoost with:\n pip install -U shap xgboost")


# ====================================================
# 7️⃣ MAIN EXECUTION
# ====================================================
def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_data()
    df_clean = clean_and_prepare(df)
    X, Y = prepare_xy(df_clean)
    model, X_test_scaled, y_test, scaler, X_test_df = train_model(X, Y)
    y_pred_proba = evaluate_model(model, X_test_scaled, y_test)

    explain_model(model, X_test_scaled[:300], pd.DataFrame(X_test_scaled[:300], columns=X.columns))

    os.makedirs("models", exist_ok=True)
    model.save_model("models/xgb_model.json")
    print("💾 Model saved at models/xgb_model.json")


if __name__ == "__main__":
    main()
