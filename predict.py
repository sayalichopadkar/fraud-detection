"""Score new transactions with the saved model.

    python predict.py new_transactions.csv
"""
import sys

import joblib
import pandas as pd

bundle = joblib.load("models/best_model.joblib")
df = pd.read_csv(sys.argv[1])
X = bundle["scaler"].transform(df[bundle["features"]].values)
df["fraud_probability"] = bundle["model"].predict_proba(X)[:, 1]
df["flagged"] = df["fraud_probability"] >= bundle["threshold"]
print(df[["fraud_probability", "flagged"]].describe(include="all"))
df.to_csv("scored_transactions.csv", index=False)
print(f"{int(df.flagged.sum())} of {len(df)} transactions flagged -> scored_transactions.csv")
