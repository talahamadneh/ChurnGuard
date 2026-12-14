"""Binary Euclidean KNN with uniform votes."""
import numpy as np


class ScratchKNN:
    def __init__(self, k=5):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = k

    @staticmethod
    def _matrix(X):
        X = np.asarray(X)
        if X.ndim != 2 or 0 in X.shape or X.dtype.kind not in "iuf":
            raise ValueError("Expected a nonempty real numeric matrix")
        X = X.astype(float)
        if not np.isfinite(X).all():
            raise ValueError("Non-finite input")
        return X

    def fit(self, X, y):
        X = self._matrix(X)
        y = np.asarray(y)
        if self.k > len(X):
            raise ValueError("k exceeds training size")
        if y.shape != (len(X),) or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected one 0/1 label per row")
        self.X = X
        self.y = y.astype(int)
        return self

    def predict_proba(self, X):
        if not hasattr(self, "X"):
            raise RuntimeError("Call fit first")
        X = self._matrix(X)
        if X.shape[1] != self.X.shape[1]:
            raise ValueError("Wrong feature count")
        votes = []
        for query in X:
            distances = np.sqrt(np.sum((self.X - query) ** 2, axis=1))
            # Equal distances retain the original training order.
            nearest = np.argsort(distances, kind="stable")[:self.k]
            votes.append(np.bincount(self.y[nearest], minlength=2) / self.k)
        return np.array(votes)

    def predict(self, X):
        # argmax returns the first maximum, so a vote tie goes to 0.
        return self.predict_proba(X).argmax(axis=1)
