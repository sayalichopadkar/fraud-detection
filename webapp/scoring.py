"""Loads the trained model bundle and scores transactions."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"


class ModelNotTrained(RuntimeError):
    pass


class Scorer:
    def __init__(self, path: Path = MODEL_PATH):
        if not path.exists():
            raise ModelNotTrained(
                f"No trained model at {path}. Run `python main.py` first to train it.")
        try:
            b = joblib.load(path)
        except Exception as e:
            raise ModelNotTrained(
                f"The saved model could not be loaded on this computer ({str(e).splitlines()[0][:120]}). "
                "Run `python main.py` to train it here, then start the app again.")
        self.model, self.scaler = b["model"], b["scaler"]
        self.features: list[str] = b["features"]
        self.default_threshold: float = float(b["threshold"])
        self.model_name = type(self.model).__name__
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None and hasattr(self.model, "coef_"):
            imp = np.abs(self.model.coef_[0])
        self.importance = (np.asarray(imp) / np.sum(imp)) if imp is not None \
            else np.ones(len(self.features)) / len(self.features)

    # -- validation --------------------------------------------------
    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            shown = ", ".join(missing[:6]) + (" …" if len(missing) > 6 else "")
            raise ValueError(f"Missing required column(s): {shown}")
        X = df[self.features].apply(pd.to_numeric, errors="coerce")
        bad = X.isna().any(axis=1)
        if bad.any():
            rows = (np.where(bad)[0][:5] + 2).tolist()   # +2 = header + 1-based
            raise ValueError(f"Non-numeric or empty values in row(s) {rows}.")
        if (X["Amount"] < 0).any():
            raise ValueError("Amount cannot be negative.")
        return X

    # -- scoring -----------------------------------------------------
    def score(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = self.validate(df)
        Xs = self.scaler.transform(X.values)
        return self.model.predict_proba(Xs)[:, 1], Xs

    @staticmethod
    def risk(p: float, threshold: float) -> str:
        if p >= threshold:
            return "high"
        if p >= threshold / 2:
            return "medium"
        return "low"

    def explain(self, x_scaled: np.ndarray, top: int = 5) -> list[dict]:
        """Approximate reasons: global importance x how unusual the value is."""
        contrib = self.importance * np.abs(x_scaled)
        idx = np.argsort(contrib)[::-1][:top]
        total = contrib.sum() or 1
        return [{
            "feature": self.features[i],
            "direction": "unusually high" if x_scaled[i] > 0 else "unusually low",
            "deviation": round(float(x_scaled[i]), 2),
            "share": round(float(contrib[i] / total * 100), 1),
        } for i in idx]
