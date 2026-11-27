"""Picks the ML backend: scikit-learn when it loads, otherwise the numpy-only toolkit.

Set FRAUD_NUMPY_ONLY=1 to force the numpy backend.
"""
import os

try:
    if os.environ.get("FRAUD_NUMPY_ONLY") == "1":
        raise ImportError("numpy backend forced")
    from sklearn.model_selection import train_test_split          # noqa: F401
    from sklearn.preprocessing import RobustScaler                 # noqa: F401
    from sklearn.metrics import (average_precision_score, confusion_matrix,  # noqa: F401
                                 f1_score, precision_recall_curve, precision_score,
                                 recall_score, roc_auc_score, roc_curve)
    BACKEND = "scikit-learn"
except Exception as e:      # ImportError, or a DLL blocked by Windows policy
    from .npml import (RobustScaler, average_precision_score, confusion_matrix,  # noqa: F401
                       f1_score, precision_recall_curve, precision_score,
                       recall_score, roc_auc_score, roc_curve, train_test_split)
    BACKEND = "numpy"
    BACKEND_REASON = str(e).splitlines()[0][:160]
    print(f"[info] scikit-learn unavailable ({BACKEND_REASON}). Using the numpy-only backend.")
