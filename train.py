import pandas as pd
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report
import joblib

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv("PS_20174392719_1491204439457_log.csv")

# Take sample (large but manageable)
df = df.sample(n=500000, random_state=42)

# ==============================
# BALANCE DATA (1:5 ratio)
# ==============================
fraud = df[df["isFraud"] == 1]
normal = df[df["isFraud"] == 0].sample(n=len(fraud) * 5, random_state=42)

df = pd.concat([fraud, normal])

# ==============================
# CLEAN DATA
# ==============================
df = df.drop(["nameOrig", "nameDest", "isFlaggedFraud", "step"], axis=1)

# Convert categorical
df["type"] = df["type"].astype("category").cat.codes

# Convert numeric → float
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
df[numeric_cols] = df[numeric_cols].astype("float64")

# ==============================
# FEATURE ENGINEERING
# ==============================
df["balance_diff"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["dest_diff"] = df["newbalanceDest"] - df["oldbalanceDest"]

# ==============================
# SPLIT
# ==============================
X = df.drop("isFraud", axis=1)
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ==============================
# MODEL
# ==============================
model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=31,
    # num_leaves=63,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# ==============================
# EVALUATE
# ==============================
y_pred = model.predict(X_test)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

# ==============================
# SAVE
# ==============================
joblib.dump(model, "model.pkl")

print("✅ Model saved")