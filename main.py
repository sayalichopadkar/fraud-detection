"""Credit Card Fraud Detection - full pipeline.

    python main.py

1. Load & explore  2. SMOTE  3. Train RF / XGBoost  4. Evaluate
Outputs: outputs/metrics.json, outputs/figures/*.png, models/best_model.joblib

The web app calls `run_pipeline(extra=...)` to retrain with analyst-labelled
transactions (confirmed fraud, false alarms, missed fraud).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.balancing import apply_smote
from src.compat import BACKEND, RobustScaler, train_test_split
from src.data_loader import FEATURES, explore, load_data, make_synthetic
from src.evaluate import evaluate, pick_threshold
from src.models import get_models

ROOT = Path(__file__).resolve().parent
OUT, MOD = ROOT / "outputs", ROOT / "models"
SEED, TARGET_RECALL, K_FOLDS = 42, 0.85, 4
EXTRA_WEIGHT = 3          # analyst-labelled rows count 3x (they are recent, verified cases)


def stratified_folds(y, k, seed):
    """Indices of k folds with the same fraud share in each."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].extend(chunk.tolist())
    return [np.array(sorted(f)) for f in folds]


def run_pipeline(extra: pd.DataFrame | None = None, model_path: Path | None = None,
                 out_dir: Path | None = None, fast: bool = False, log=print) -> dict:
    """Train, evaluate and save the best model. Returns the metrics report.

    extra: optional labelled rows (FEATURES + Class) added to the training split only,
           so the untouched test set stays comparable between runs.
    """
    model_path = Path(model_path or MOD / "best_model.joblib")
    out_dir = Path(out_dir or OUT)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    k_folds = 2 if fast else K_FOLDS

    # 1. Load & explore -------------------------------------------------
    if fast:
        df, source = make_synthetic(n_rows=20_000, fraud_rate=0.01), "Synthetic (fast)"
    else:
        df, source = load_data()
    eda = explore(df, log=log)
    eda["source"] = source

    X, y = df[FEATURES].values, df["Class"].values
    # 80 / 20 stratified split: development (training + threshold CV) / untouched test
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    n_extra = 0
    if extra is not None and len(extra):
        ex = extra[FEATURES + ["Class"]].astype(float)
        n_extra = len(ex)
        X_tr = np.vstack([X_tr] + [ex[FEATURES].values] * EXTRA_WEIGHT)
        y_tr = np.concatenate([y_tr] + [ex["Class"].values.astype(int)] * EXTRA_WEIGHT)
        log(f"\nAdded {n_extra} analyst-labelled transactions "
            f"({int(ex['Class'].sum())} fraud, weight x{EXTRA_WEIGHT}) to the training data.")

    scaler = RobustScaler().fit(X_tr)          # robust to Amount outliers
    X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)

    # 2. SMOTE on training data only (never on the test set -> no leakage)
    X_bal, y_bal, smote_engine = apply_smote(X_tr, y_tr, ratio=0.5, seed=SEED, log=log)

    # 3 + 4. Train and evaluate -----------------------------------------
    folds = stratified_folds(y_tr, k_folds, SEED)
    results, fitted = [], {}
    for name, model in get_models(SEED).items():
        log(f"\nTraining {name} ...")
        try:
            # out-of-fold scores (SMOTE inside each fold) -> a stable alert threshold
            oof = np.zeros(len(y_tr))
            for k, val_idx in enumerate(folds):
                tr_idx = np.setdiff1d(np.arange(len(y_tr)), val_idx)
                Xf, yf, _ = apply_smote(X_tr[tr_idx], y_tr[tr_idx], ratio=0.5, seed=SEED + k, quiet=True)
                m = get_models(SEED)[name]
                m.fit(Xf, yf)
                oof[val_idx] = m.predict_proba(X_tr[val_idx])[:, 1]
            thr = pick_threshold(y_tr, oof, TARGET_RECALL)
            log(f"  {k_folds}-fold CV threshold for {TARGET_RECALL:.0%} recall: {thr:.4f}")
            model.fit(X_bal, y_bal)
            results.append(evaluate(name, y_te, model.predict_proba(X_te)[:, 1], thr, log=log))
            fitted[name] = model
        except Exception as e:          # e.g. a library blocked on this computer
            log(f"  skipped {name}: {e}")
    if not results:
        raise RuntimeError("No model could be trained. See the messages above.")

    # Best model: highest PR-AUC (the right ranking metric for rare fraud)
    best = max(results, key=lambda r: r["pr_auc"])
    if model_path.exists():                     # keep one previous version for roll-back
        prev = model_path.with_name("previous_model.joblib")
        prev.write_bytes(model_path.read_bytes())
        mprev = out_dir / "metrics.json"
        if mprev.exists():
            (out_dir / "previous_metrics.json").write_text(mprev.read_text())
    joblib.dump({"model": fitted[best["model"]], "scaler": scaler,
                 "threshold": best["threshold"], "features": FEATURES}, model_path)

    # Feature importance: Random Forest if trained, else the best model that has it
    src_model = fitted.get("Random Forest") or fitted[best["model"]]
    raw = getattr(src_model, "feature_importances_", None)
    if raw is None:
        raw = np.abs(getattr(src_model, "coef_", np.ones((1, len(FEATURES))))[0])
    raw = np.asarray(raw, float) / (np.sum(raw) or 1)
    imp = sorted(zip(FEATURES, raw), key=lambda t: -t[1])[:12]

    bins = np.linspace(0, 6, 31)
    report = {
        "eda": eda,
        "split": {"train": int(len(y_tr)), "cv_folds": k_folds, "test": int(len(y_te)),
                  "test_fraud": int(y_te.sum()), "analyst_labels": n_extra},
        "smote": {"engine": smote_engine, "before_fraud": int(y_tr.sum()),
                  "after_fraud": int(y_bal.sum()), "legit": int((y_bal == 0).sum())},
        "target_recall": TARGET_RECALL,
        "results": results,
        "best_model": best["model"],
        "backend": BACKEND,
        "feature_importance": [[f, round(float(v), 4)] for f, v in imp],
        "amount_hist": {
            "bins": bins.round(2).tolist(),
            "legit": np.histogram(np.log10(df.loc[df.Class == 0, "Amount"] + 1), bins=bins, density=True)[0].round(4).tolist(),
            "fraud": np.histogram(np.log10(df.loc[df.Class == 1, "Amount"] + 1), bins=bins, density=True)[0].round(4).tolist(),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    try:
        save_figures(report, out_dir / "figures")
    except Exception as e:
        log(f"[info] figures skipped: {e}")
    log(f"\nBest model: {best['model']}  ->  {model_path}")
    return report


def save_figures(r, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for res in r["results"]:
        a = np.array(res["roc_curve"]); ax[0].plot(a[:, 0], a[:, 1], label=f"{res['model']} ({res['roc_auc']})")
        b = np.array(res["pr_curve"]);  ax[1].plot(b[:, 0], b[:, 1], label=f"{res['model']} ({res['pr_auc']})")
    ax[0].plot([0, 1], [0, 1], "--", c="grey"); ax[0].set(title="ROC curve", xlabel="FPR", ylabel="TPR")
    ax[1].set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
    for a in ax: a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "curves.png", dpi=130); plt.close(fig)

    f, v = zip(*r["feature_importance"][::-1])
    fig, ax = plt.subplots(figsize=(7, 5)); ax.barh(f, v, color="#ff5c7a")
    ax.set_title("Top features"); fig.tight_layout()
    fig.savefig(fig_dir / "feature_importance.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    run_pipeline()
