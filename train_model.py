# ============================================================
# train_model.py — Heart Disease Prediction Model
# Task 1: Data Understanding & Preprocessing
# Task 2: Model Development
# ============================================================

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─────────────────────────────────────────
# TASK 1: Data Understanding & Preprocessing
# ─────────────────────────────────────────

# 1. Load the dataset
print("=" * 55)
print("TASK 1: DATA UNDERSTANDING AND PREPROCESSING")
print("=" * 55)

df = pd.read_csv("heart.csv")

# 2. Display first five records
print("\n[1] First 5 Records:")
print(df.head())

# 3. Identify features and target variable
numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
numerical_features.remove("target")  # exclude target
target_variable = "target"

print(f"\n[2] Numerical Features ({len(numerical_features)}):")
print(numerical_features)

print(f"\n[3] Target Variable: '{target_variable}'")
print(f"    Classes: 0 = No Heart Disease, 1 = Heart Disease")
print(f"    Distribution:\n{df[target_variable].value_counts()}")

# 4. Check for missing values
print("\n[4] Missing Values per Column:")
missing = df.isnull().sum()
print(missing)
print(f"\n    Total missing values: {missing.sum()}")
if missing.sum() == 0:
    print("    ✓ No missing values found — dataset is clean.")

# Feature matrix and target vector
X = df.drop("target", axis=1)
y = df["target"]

# 5. Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n[5] Dataset Split:")
print(f"    Training set  : {X_train.shape[0]} samples (80%)")
print(f"    Testing  set  : {X_test.shape[0]} samples (20%)")

# ─────────────────────────────────────────
# TASK 2: Model Development
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("TASK 2: MODEL DEVELOPMENT")
print("=" * 55)

# Build Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42
)

# Train
print("\n[1] Training Random Forest Classifier...")
model.fit(X_train, y_train)
print("    ✓ Model trained successfully.")

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[2] Model Evaluation:")
print(f"    Accuracy Score : {accuracy * 100:.2f}%")
print(f"\n    Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=["No Heart Disease", "Heart Disease"]))

print(f"    Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"    {cm}")

# Save trained model using Joblib
joblib.dump(model, "model.pkl")
print("\n[3] Model saved as 'model.pkl' using Joblib ✓")

# Save feature names for API reference
feature_names = X.columns.tolist()
joblib.dump(feature_names, "feature_names.pkl")
print("[4] Feature names saved as 'feature_names.pkl' ✓")

print("\n" + "=" * 55)
print("Training complete. Model ready for deployment.")
print("=" * 55)
