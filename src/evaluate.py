"""Step 4 - Evaluate with precision, recall and ROC-AUC."""
import numpy as np
from .compat import (average_precision_score, confusion_matrix, f1_score,
                     precision_recall_curve, precision_score, recall_score,
                     roc_auc_score, roc_curve)


def pick_threshold(y_true, proba, min_recall: float = 0.90) -> float:
    """Highest threshold that still reaches the target recall
    (=> best precision at high recall). Chosen on validation data."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    ok = np.where(rec[:-1] >= min_recall)[0]
    if len(ok) == 0:
        return 0.5
    best = ok[np.argmax(prec[ok])]
    return float(thr[best])


def evaluate(name, y_true, proba, threshold, log=print) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    fpr, tpr, _ = roc_curve(y_true, proba)
    prec, rec, _ = precision_recall_curve(y_true, proba)

    def thin(a, b, n=200):  # downsample curves for the report
        i = np.unique(np.linspace(0, len(a) - 1, min(n, len(a))).astype(int))
        return [[round(float(a[j]), 4), round(float(b[j]), 4)] for j in i]

    # PR curve: interpolated precision (best precision at recall >= r) on a recall grid
    grid = np.linspace(0, 1, 101)
    pr_pts = [[round(float(r), 4), round(float(prec[rec >= r].max()), 4)] for r in grid]

    res = {
        "model": name,
        "threshold": round(threshold, 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": thin(fpr, tpr),
        "pr_curve": pr_pts,
    }
    log(f"\n--- {name} (threshold={res['threshold']}) ---")
    log(f"precision={res['precision']}  recall={res['recall']}  f1={res['f1']}  "
          f"roc_auc={res['roc_auc']}  pr_auc={res['pr_auc']}")
    log(f"TP={tp}  FN={fn}  FP={fp}  TN={tn}")
    return res
