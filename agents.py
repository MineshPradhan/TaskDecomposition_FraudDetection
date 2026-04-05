import joblib
import numpy as np

model = joblib.load("model.pkl")

# 🔥 FIXED FEATURE ORDER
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

# ===============================
# PREPROCESS
# ===============================
def preprocess(transaction):
    t = transaction.copy()

    # Convert type
    type_map = {
        "PAYMENT": 0,
        "TRANSFER": 1,
        "CASH_OUT": 2,
        "DEBIT": 3,
        "CASH_IN": 4
    }

    if isinstance(t["type"], str):
        t["type"] = type_map.get(t["type"], 0)

    # Feature engineering
    t["balance_diff"] = t["oldbalanceOrg"] - t["newbalanceOrig"]
    t["dest_diff"] = t["newbalanceDest"] - t["oldbalanceDest"]

    # Ensure correct order + float
    features = [float(t[col]) for col in FEATURE_ORDER]

    return np.array(features).reshape(1, -1)

# ===============================
# BASELINE
# ===============================
def baseline_agent(transaction):
    features = preprocess(transaction)
    pred = model.predict(features)[0]

    return {"prediction": int(pred)}

# ===============================
# COT
# ===============================
def cot_agent(transaction):
    reasoning = []

    if transaction["amount"] > 200000:
        reasoning.append("High amount")

    if transaction["oldbalanceOrg"] - transaction["newbalanceOrig"] != transaction["amount"]:
        reasoning.append("Balance mismatch")

    features = preprocess(transaction)
    pred = model.predict(features)[0]

    return {"prediction": int(pred), "reasoning": reasoning}

# ===============================
# DECOMPOSED
# ===============================
def decomposed_agent(transaction):
    steps = {}

    steps["amount_check"] = transaction["amount"] > 200000

    balance_diff = transaction["oldbalanceOrg"] - transaction["newbalanceOrig"]
    steps["balance_check"] = balance_diff == transaction["amount"]

    risk = 0
    if steps["amount_check"]:
        risk += 1
    if not steps["balance_check"]:
        risk += 1

    features = preprocess(transaction)

    # 🔥 Use probability instead of hard prediction
    prob = model.predict_proba(features)[0][1]  # fraud probability
    model_pred = 1 if prob > 0.7 else 0

    # 🔥 SMART FUSION
    if risk >= 2:
        final_pred = 1 if prob > 0.3 else model_pred
    else:
        final_pred = model_pred

    return {
        "prediction": int(final_pred),
        "steps": steps,
        "model_confidence": float(prob)
    }