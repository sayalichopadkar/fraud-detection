"""Step 3 - Train Random Forest / XGBoost (plus a logistic baseline)."""
from .compat import BACKEND


def _xgboost(seed):
    try:
        from xgboost import XGBClassifier
    except Exception:          # not installed, or blocked
        return None
    return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, eval_metric="aucpr",
                         n_jobs=-1, random_state=seed)


def get_models(seed: int = 42) -> dict:
    if BACKEND == "scikit-learn":
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000, C=0.1),
            "Random Forest": RandomForestClassifier(
                n_estimators=300, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        }
        xgb = _xgboost(seed)
        models["XGBoost" if xgb else "Gradient Boosting (XGBoost fallback)"] = xgb or \
            HistGradientBoostingClassifier(max_iter=400, max_depth=5, learning_rate=0.05,
                                           l2_regularization=1.0, random_state=seed)
        return models

    # numpy backend (scikit-learn / scipy not loadable on this computer)
    from .npml import LogisticRegression, MLPClassifier
    models = {
        "Logistic Regression": LogisticRegression(C=0.1, random_state=seed),
        "Neural Network": MLPClassifier(random_state=seed),
    }
    xgb = _xgboost(seed)
    if xgb is not None:
        models["XGBoost"] = xgb
    return models
