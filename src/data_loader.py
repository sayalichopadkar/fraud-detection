"""Step 1 - Load and explore transaction data.

Uses the Kaggle "Credit Card Fraud Detection" dataset (data/creditcard.csv)
when present. If it is missing, a synthetic dataset with the same schema
(Time, V1..V28, Amount, Class) and a ~0.17% fraud rate is generated so the
pipeline runs end to end.
Download the real data: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def make_synthetic(n_rows: int = 150_000, fraud_rate: float = 0.0017,
                   seed: int = 42) -> pd.DataFrame:
    """Generate data that mimics the PCA-anonymised Kaggle dataset."""
    rng = np.random.default_rng(seed)
    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud

    # PCA components have decreasing variance
    scales = np.linspace(1.9, 0.3, 28)
    legit_v = rng.normal(0, 1, (n_legit, 28)) * scales

    # Fraud shifts on the components known to be informative in the real data
    shift = np.zeros(28)
    for comp, s in {14: -2.6, 12: -2.2, 10: -2.0, 17: -1.9, 4: 1.7,
                    11: 1.6, 3: -1.5, 16: -1.4, 7: -1.3, 2: 1.1}.items():
        shift[comp - 1] = s
    fraud_v = (rng.normal(0, 1, (n_fraud, 28)) * scales * 1.6) + shift * scales

    # A slice of frauds look normal (camouflaged) -> realistic overlap
    camo = rng.random(n_fraud) < 0.05
    fraud_v[camo] = rng.normal(0, 1, (camo.sum(), 28)) * scales

    legit_amt = rng.lognormal(3.4, 1.3, n_legit)
    fraud_amt = np.where(rng.random(n_fraud) < 0.55,
                         rng.uniform(0.5, 5, n_fraud),        # card testing
                         rng.lognormal(4.6, 1.1, n_fraud))     # cash-out

    df = pd.DataFrame(np.vstack([legit_v, fraud_v]),
                      columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", rng.uniform(0, 172_800, n_rows).round())
    df["Amount"] = np.concatenate([legit_amt, fraud_amt]).round(2)
    df["Class"] = np.r_[np.zeros(n_legit, int), np.ones(n_fraud, int)]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_data() -> tuple[pd.DataFrame, str]:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH), "Kaggle creditcard.csv"
    return make_synthetic(), "Synthetic (Kaggle schema)"


def explore(df: pd.DataFrame, log=print) -> dict:
    """Basic EDA summary printed to console and returned for the report."""
    counts = df["Class"].value_counts().to_dict()
    summary = {
        "rows": int(len(df)),
        "features": len(FEATURES),
        "legit": int(counts.get(0, 0)),
        "fraud": int(counts.get(1, 0)),
        "fraud_pct": round(100 * counts.get(1, 0) / len(df), 4),
        "missing_values": int(df.isna().sum().sum()),
        "amount_median_legit": float(df.loc[df.Class == 0, "Amount"].median()),
        "amount_median_fraud": float(df.loc[df.Class == 1, "Amount"].median()),
    }
    log("\n=== DATA EXPLORATION ===")
    for k, v in summary.items():
        log(f"{k:>22}: {v}")
    return summary
