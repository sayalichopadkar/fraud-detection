"""Step 2 - Balance classes with SMOTE (training set only!)."""
import numpy as np

from .compat import BACKEND

HAS_IMBLEARN = False
if BACKEND == "scikit-learn":
    try:
        from imblearn.over_sampling import SMOTE as _ImbSMOTE
        HAS_IMBLEARN = True
    except Exception:
        pass


def _smote_numpy(X, y, ratio, k, seed):
    """SMOTE in plain numpy: interpolate between a fraud and one of its k nearest frauds."""
    rng = np.random.default_rng(seed)
    X_min = X[y == 1]
    n_target = int(ratio * (y == 0).sum())
    n_new = max(n_target - len(X_min), 0)
    sq = (X_min ** 2).sum(1)
    d = sq[:, None] + sq[None, :] - 2 * X_min @ X_min.T      # pairwise squared distances
    np.fill_diagonal(d, np.inf)
    k = min(k, len(X_min) - 1)
    idx = np.argsort(d, axis=1)[:, :k]
    base = rng.integers(0, len(X_min), n_new)
    neigh = idx[base, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    X_new = X_min[base] + gap * (X_min[neigh] - X_min[base])
    return np.vstack([X, X_new]), np.r_[y, np.ones(n_new, dtype=y.dtype)]


def apply_smote(X, y, ratio: float = 0.5, k: int = 5, seed: int = 42, quiet: bool = False, log=print):
    """Oversample frauds until fraud:legit == ratio (0.5 = 1 fraud per 2 legit)."""
    X, y = np.asarray(X), np.asarray(y)
    if HAS_IMBLEARN:
        X_res, y_res = _ImbSMOTE(sampling_strategy=ratio, k_neighbors=k,
                                 random_state=seed).fit_resample(X, y)
        engine = "imblearn.SMOTE"
    else:
        X_res, y_res = _smote_numpy(X, y, ratio, k, seed)
        engine = "built-in SMOTE (numpy)"
    if quiet:
        return X_res, y_res, engine
    log(f"\n=== SMOTE ({engine}) ===")
    log(f"before: legit={int((y == 0).sum())}, fraud={int((y == 1).sum())}")
    log(f" after: legit={int((y_res == 0).sum())}, fraud={int((y_res == 1).sum())}")
    return X_res, y_res, engine
