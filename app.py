import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==============================
# LOAD MODEL
# ==============================
model = joblib.load("model.pkl")

# Feature order (must match training)
FEATURE_ORDER = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_diff",
    "dest_diff"
]

# ==============================
# PREPROCESS FUNCTION
# ==============================
def preprocess(df):
    df = df.copy()

    # Drop unnecessary columns if present
    for col in ["nameOrig", "nameDest", "isFlaggedFraud", "step"]:
        if col in df.columns:
            df = df.drop(col, axis=1)

    # Encode type
    type_map = {
        "PAYMENT": 0,
        "TRANSFER": 1,
        "CASH_OUT": 2,
        "DEBIT": 3,
        "CASH_IN": 4
    }
    df["type"] = df["type"].map(type_map)

    # Feature engineering
    df["balance_diff"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["dest_diff"] = df["newbalanceDest"] - df["oldbalanceDest"]

    # Ensure correct order
    df = df[FEATURE_ORDER]

    return df.astype(float)


# ==============================
# UI
# ==============================
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

st.title("💳 Banking Fraud Detection Dashboard")
st.markdown("Upload your dataset or use default sample")

# ==============================
# FILE UPLOAD
# ==============================
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Using default dataset (sample)")
    df = pd.read_csv("PS_20174392719_1491204439457_log.csv").sample(1000)

# Show data
st.subheader("📄 Dataset Preview")
st.dataframe(df.head())

# ==============================
# PREDICTION
# ==============================
if st.button("🚀 Run Fraud Detection"):

    df_processed = preprocess(df)

    preds = model.predict(df_processed)
    df["Prediction"] = preds

    fraud_count = (preds == 1).sum()
    normal_count = (preds == 0).sum()

    # ==============================
    # METRICS
    # ==============================
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", len(df))
    col2.metric("Fraud Detected", fraud_count)
    col3.metric("Normal Transactions", normal_count)

    # ==============================
    # BAR CHART
    # ==============================
    st.subheader("📊 Fraud vs Normal")
    chart_data = pd.DataFrame({
        "Category": ["Fraud", "Normal"],
        "Count": [fraud_count, normal_count]
    })

    st.bar_chart(chart_data.set_index("Category"))

    # ==============================
    # SHOW RESULTS
    # ==============================
    st.subheader("🔍 Predictions")
    st.dataframe(df.head(50))