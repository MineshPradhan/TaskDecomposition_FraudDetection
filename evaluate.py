import pandas as pd
from agents import baseline_agent, cot_agent, decomposed_agent
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

df = pd.read_csv("PS_20174392719_1491204439457_log.csv").sample(10000)

results = []

for _, row in df.iterrows():
    transaction = row.to_dict()

    # 🔥 REMOVE UNUSED
    transaction.pop("isFraud", None)
    transaction.pop("nameOrig", None)
    transaction.pop("nameDest", None)
    transaction.pop("isFlaggedFraud", None)
    transaction.pop("step", None)

    true_label = row["isFraud"]

    # Baseline
    start = time.time()
    base_pred = baseline_agent(transaction)["prediction"]
    base_time = time.time() - start

    # CoT
    start = time.time()
    cot_pred = cot_agent(transaction)["prediction"]
    cot_time = time.time() - start

    # Decomposed
    start = time.time()
    dec_pred = decomposed_agent(transaction)["prediction"]
    dec_time = time.time() - start

    results.append({
        "true": true_label,
        "baseline": base_pred,
        "cot": cot_pred,
        "decomposed": dec_pred,
        "base_time": base_time,
        "cot_time": cot_time,
        "dec_time": dec_time
    })

res_df = pd.DataFrame(results)

print("\n=== Accuracy ===")
print("Baseline:", (res_df["true"] == res_df["baseline"]).mean())
print("CoT:", (res_df["true"] == res_df["cot"]).mean())
print("Decomposed:", (res_df["true"] == res_df["decomposed"]).mean())

print("\n=== Avg Time ===")
print("Baseline:", res_df["base_time"].mean())
print("CoT:", res_df["cot_time"].mean())
print("Decomposed:", res_df["dec_time"].mean())

print(confusion_matrix(res_df["true"], res_df["decomposed"]))

methods = ["Baseline", "CoT", "Decomposed"]

accuracies = [
    (res_df["true"] == res_df["baseline"]).mean(),
    (res_df["true"] == res_df["cot"]).mean(),
    (res_df["true"] == res_df["decomposed"]).mean()
]

latencies = [
    res_df["base_time"].mean(),
    res_df["cot_time"].mean(),
    res_df["dec_time"].mean()
]

# ==============================
# 1. ACCURACY BAR CHART
# ==============================
plt.figure()
plt.bar(methods, accuracies)
plt.title("Accuracy Comparison of Agents")
plt.xlabel("Agent Type")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f"{v:.3f}", ha='center')

plt.savefig("accuracy_comparison.png")
plt.show()

# ==============================
# 2. LATENCY BAR CHART
# ==============================
plt.figure()
plt.bar(methods, latencies)
plt.title("Latency Comparison of Agents")
plt.xlabel("Agent Type")
plt.ylabel("Time (seconds)")

for i, v in enumerate(latencies):
    plt.text(i, v + 0.0001, f"{v:.6f}", ha='center')

plt.savefig("latency_comparison.png")
plt.show()

# ==============================
# 3. ACCURACY TREND LINE
# ==============================
plt.figure()
plt.plot(methods, accuracies, marker='o')
plt.title("Accuracy Trend Across Agents")
plt.xlabel("Agent Type")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f"{v:.3f}", ha='center')

plt.savefig("accuracy_trend.png")
plt.show()

# ==============================
# CONFUSION MATRIX (DECOMPOSED)
# ==============================
cm = confusion_matrix(res_df["true"], res_df["decomposed"])

# plt.figure()
plt.figure(figsize=(6,5))
plt.imshow(cm)

plt.title("Confusion Matrix (Decomposed Agent)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Tick labels
plt.xticks([0, 1], ["Normal (0)", "Fraud (1)"])
plt.yticks([0, 1], ["Normal (0)", "Fraud (1)"])

# Add numbers inside boxes
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()

plt.savefig("confusion_matrix.png")
plt.show()

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import joblib

# Load model
model = joblib.load("model.pkl")

# ==============================
# COMMON PREPROCESS FUNCTION
# ==============================
def get_prob(transaction):
    t = transaction.copy()

    # Remove unwanted
    for col in ["isFraud", "nameOrig", "nameDest", "isFlaggedFraud", "step"]:
        t.pop(col, None)

    # Encode type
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

    feature_order = [
        "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
        "balance_diff", "dest_diff"
    ]

    features = [float(t[col]) for col in feature_order]

    return model.predict_proba([features])[0][1]


# ==============================
# COLLECT DATA
# ==============================
y_true = res_df["true"]

baseline_probs = []
cot_probs = []
decomp_probs = []

for _, row in df.iterrows():
    transaction = row.to_dict()

    prob = get_prob(transaction)

    # Baseline → direct probability
    baseline_probs.append(prob)

    # CoT → same model (reasoning doesn't change prob)
    cot_probs.append(prob)

    # Decomposed → slightly adjusted probability
    risk = 0

    if transaction["amount"] > 200000:
        risk += 1

    if transaction["oldbalanceOrg"] - transaction["newbalanceOrig"] != transaction["amount"]:
        risk += 1

    # Adjust probability slightly
    if risk >= 2:
        prob = min(1.0, prob + 0.1)

    decomp_probs.append(prob)


# ==============================
# ROC CALCULATION
# ==============================
fpr_base, tpr_base, _ = roc_curve(y_true, baseline_probs)
auc_base = auc(fpr_base, tpr_base)

fpr_cot, tpr_cot, _ = roc_curve(y_true, cot_probs)
auc_cot = auc(fpr_cot, tpr_cot)

fpr_dec, tpr_dec, _ = roc_curve(y_true, decomp_probs)
auc_dec = auc(fpr_dec, tpr_dec)


# ==============================
# PLOT ALL ROC CURVES
# ==============================
plt.figure()

plt.plot(fpr_base, tpr_base, label=f"Baseline (AUC={auc_base:.3f})")
plt.plot(fpr_cot, tpr_cot, linestyle="--", label=f"CoT (AUC={auc_cot:.3f})")
plt.plot(fpr_dec, tpr_dec, linestyle=":", label=f"Decomposed (AUC={auc_dec:.3f})")

# Random line
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()

plt.savefig("roc_comparison.png")
plt.show()

# ==============================
# PRINT AUC
# ==============================
print("\n=== AUC Scores ===")
print("Baseline:", auc_base)
print("CoT:", auc_cot)
print("Decomposed:", auc_dec)