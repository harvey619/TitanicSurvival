"""
Train a logistic regression model on the Titanic dataset and export weights as JSON.
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json

# Load data
df = pd.read_csv("real_titanic_clean.csv")

# Drop rows with missing Survived
df = df.dropna(subset=["Survived"])

# --- Feature Engineering ---

# Sex: male=1, female=0
df["Sex_encoded"] = (df["Sex"] == "male").astype(int)

# Embarked: one-hot (S, C, Q) — drop S as baseline
df["Embarked"] = df["Embarked"].fillna("S")
df["Embarked_C"] = (df["Embarked"] == "C").astype(int)
df["Embarked_Q"] = (df["Embarked"] == "Q").astype(int)

# Title grouping
title_map = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mrs": "Mrs",
    "Master": "Master",
    "Dr": "Rare",
    "Rev": "Rare",
}
df["Title_grouped"] = df["Title"].map(title_map).fillna("Rare")
# One-hot — drop "Mr" as baseline
df["Title_Miss"] = (df["Title_grouped"] == "Miss").astype(int)
df["Title_Mrs"] = (df["Title_grouped"] == "Mrs").astype(int)
df["Title_Master"] = (df["Title_grouped"] == "Master").astype(int)
df["Title_Rare"] = (df["Title_grouped"] == "Rare").astype(int)

# IsAlone
df["IsAlone"] = (df["Family_Size"] == 0).astype(int)

# Features to use
feature_cols = [
    "Pclass", "Sex_encoded", "Age", "SibSp", "Parch", "Fare",
    "Embarked_C", "Embarked_Q",
    "Title_Miss", "Title_Mrs", "Title_Master", "Title_Rare",
    "Family_Size", "IsAlone"
]

X = df[feature_cols].values.astype(float)
y = df["Survived"].values.astype(int)

# Standardize continuous features
continuous_idx = [feature_cols.index(c) for c in ["Age", "Fare", "SibSp", "Parch", "Family_Size"]]
scaler = StandardScaler()
X_cont = X[:, continuous_idx]
scaler.fit(X_cont)
X[:, continuous_idx] = scaler.transform(X_cont)

# Train model
model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
model.fit(X, y)

accuracy = model.score(X, y)
print(f"Training accuracy: {accuracy:.4f}")

# Export weights
weights = {
    "feature_names": feature_cols,
    "coefficients": model.coef_[0].tolist(),
    "intercept": model.intercept_[0],
    "continuous_features": ["Age", "Fare", "SibSp", "Parch", "Family_Size"],
    "continuous_indices": continuous_idx,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_std": scaler.scale_.tolist(),
    "accuracy": accuracy,
}

with open("model_weights.json", "w") as f:
    json.dump(weights, f, indent=2)

print("Model weights saved to model_weights.json")
print(f"Coefficients: {dict(zip(feature_cols, model.coef_[0].tolist()))}")
print(f"Intercept: {model.intercept_[0]:.4f}")
