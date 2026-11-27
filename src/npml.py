"""Numpy-only machine learning toolkit.

Used automatically when scikit-learn / scipy cannot be loaded (for example when
Windows Smart App Control or an Application Control policy blocks scipy's DLLs).
Provides the same pieces the pipeline needs: stratified split, robust scaling,
logistic regression, a small neural network, and the evaluation metrics.
"""
import numpy as np


# ---------------------------------------------------------------- data utils
def train_test_split(X, y, test_size=0.2, stratify=None, random_state=None):
    rng = np.random.default_rng(random_state)
    y = np.asarray(y)
    labels = stratify if stratify is not None else np.zeros(len(y))
    test_idx = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        test_idx.append(idx[:int(round(len(idx) * test_size))])
    test_idx = np.concatenate(test_idx)
    mask = np.zeros(len(y), bool)
    mask[test_idx] = True
    tr, te = np.where(~mask)[0], np.where(mask)[0]
    rng.shuffle(tr); rng.shuffle(te)
    return X[tr], X[te], y[tr], y[te]


class RobustScaler:
    def fit(self, X):
        X = np.asarray(X, float)
        self.center_ = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        scale = q75 - q25
        self.scale_ = np.where(scale == 0, 1.0, scale)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.center_) / self.scale_


# ---------------------------------------------------------------- models
class _Norm:
    """Standardise + clip inputs so outliers (huge amounts) can't saturate the model."""
    def _fit_norm(self, X):
        self.mu_, sd = X.mean(0), X.std(0)
        self.sd_ = np.where(sd == 0, 1.0, sd)

    def _norm(self, X):
        return np.clip((np.asarray(X, float) - self.mu_) / self.sd_, -8, 8)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogisticRegression(_Norm):
    """L2-regularised logistic regression trained with Adam."""

    def __init__(self, C=0.1, max_iter=1500, lr=0.05, random_state=42):
        self.C, self.max_iter, self.lr, self.random_state = C, max_iter, lr, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self._fit_norm(X); X = self._norm(X)
        n, d = X.shape
        w, b = np.zeros(d), 0.0
        m, v, mb, vb = np.zeros(d), np.zeros(d), 0.0, 0.0
        lam = 1.0 / (self.C * n)
        for t in range(1, self.max_iter + 1):
            p = _sigmoid(X @ w + b)
            g = X.T @ (p - y) / n + lam * w
            gb = float(np.mean(p - y))
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= self.lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            b -= self.lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        self.w_, self.b_ = w, b
        self.coef_ = (w / self.sd_)[None, :]          # importance on the original scale
        return self

    def predict_proba(self, X):
        p = _sigmoid(self._norm(X) @ self.w_ + self.b_)
        return np.column_stack([1 - p, p])


class MLPClassifier(_Norm):
    """Small neural network (ReLU, sigmoid output, Adam, mini-batches)."""

    def __init__(self, hidden=(32,), epochs=8, batch_size=512, lr=1e-3, l2=1e-3, random_state=42):
        self.hidden, self.epochs, self.batch_size = hidden, epochs, batch_size
        self.lr, self.l2, self.random_state = lr, l2, random_state

    def _forward(self, X):
        acts = [X]
        h = X
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.maximum(0, h @ W + b)
            acts.append(h)
        out = _sigmoid(h @ self.W[-1] + self.b[-1]).ravel()
        return acts, out

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self._fit_norm(X); Xn = self._norm(X)
        rng = np.random.default_rng(self.random_state)
        sizes = [X.shape[1], *self.hidden, 1]
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(Xn))
            for s in range(0, len(Xn), self.batch_size):
                idx = order[s:s + self.batch_size]
                xb, yb = Xn[idx], y[idx]
                acts, out = self._forward(xb)
                delta = ((out - yb) / len(idx))[:, None]
                gW, gb = [None] * len(self.W), [None] * len(self.b)
                for i in range(len(self.W) - 1, -1, -1):
                    gW[i] = acts[i].T @ delta + self.l2 * self.W[i]
                    gb[i] = delta.sum(axis=0)
                    if i:
                        delta = (delta @ self.W[i].T) * (acts[i] > 0)
                grads = gW + gb
                t += 1
                for j, (p, g) in enumerate(zip(params, grads)):
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    p -= self.lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
        self.feature_importances_ = permutation_importance(self, X, y, rng)
        return self

    def predict_proba(self, X):
        _, p = self._forward(self._norm(X))
        return np.column_stack([1 - p, p])


def permutation_importance(model, X, y, rng, n=20000):
    """Drop in average precision when each feature is shuffled."""
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    Xs, ys = X[idx].copy(), y[idx]
    base = average_precision_score(ys, model.predict_proba(Xs)[:, 1])
    imp = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        saved = Xs[:, j].copy()
        Xs[:, j] = rng.permutation(saved)
        imp[j] = max(base - average_precision_score(ys, model.predict_proba(Xs)[:, 1]), 0)
        Xs[:, j] = saved
    total = imp.sum()
    return imp / total if total > 0 else np.ones(X.shape[1]) / X.shape[1]


# ---------------------------------------------------------------- metrics
def _counts(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    ends = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[ends]
    fps = (ends + 1) - tps
    return tps.astype(float), fps.astype(float), s[ends]


def roc_curve(y, s):
    tps, fps, thr = _counts(y, s)
    tps, fps = np.r_[0, tps], np.r_[0, fps]
    return fps / max(fps[-1], 1), tps / max(tps[-1], 1), np.r_[np.inf, thr]


def roc_auc_score(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def precision_recall_curve(y, s):
    tps, fps, thr = _counts(y, s)
    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / max(tps[-1], 1)
    rev = slice(None, None, -1)
    return np.r_[precision[rev], 1.0], np.r_[recall[rev], 0.0], thr[rev]


def average_precision_score(y, s):
    p, r, _ = precision_recall_curve(y, s)
    return float(-np.sum(np.diff(r) * p[:-1]))


def confusion_matrix(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tn = int(np.sum((y == 0) & (pred == 0))); fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0))); tp = int(np.sum((y == 1) & (pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def precision_score(y, pred, zero_division=0):
    (_, fp), (_, tp) = confusion_matrix(y, pred)
    return tp / (tp + fp) if tp + fp else zero_division


def recall_score(y, pred):
    (_, _), (fn, tp) = confusion_matrix(y, pred)
    return tp / (tp + fn) if tp + fn else 0.0


def f1_score(y, pred):
    p, r = precision_score(y, pred), recall_score(y, pred)
    return 2 * p * r / (p + r) if p + r else 0.0
