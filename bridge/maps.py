"""Step 4: the bridges between two (preprocessed) embedding spaces, and their controls.

Every bridge is fitted on anchor pairs ``(Xa, Ya)`` (rows are paired) and exposes
``embed_x`` / ``embed_y``, which put both modalities into one shared space where
cosine similarity is used for retrieval. This keeps evaluation identical for all
methods: rotation, ridge, CCA and the controls differ only in how that space is made.

| name        | what it is                                   | role in the paper                  |
|-------------|----------------------------------------------|------------------------------------|
| procrustes  | orthogonal R = U V^T from SVD(Xa^T Ya)       | the theorem's "one rotation"       |
| ridge       | unconstrained linear map X -> Y (RidgeCV)    | upper bound for linear bridging    |
| cca         | regularised CCA, top components              | standard cross-modal baseline      |
| random_rot  | Haar-random orthogonal matrix                | chance floor                       |
| shuffled    | Procrustes fitted on mismatched anchors      | sanity check: should be chance     |
| identity    | no map at all                                | are the spaces already aligned?    |
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV


def procrustes(xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
    """argmin_R ||Xa R - Ya||_F  s.t.  R^T R = I.   Closed form: R = U V^T, U S V^T = SVD(Xa^T Ya)."""
    u, _, vt = np.linalg.svd(xa.T @ ya)
    return u @ vt


def random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed orthogonal matrix (QR of a Gaussian, with the sign fix)."""
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    return q * np.sign(np.diag(r))


class Bridge:
    name = "base"

    def fit(self, xa: np.ndarray, ya: np.ndarray, rng: np.random.Generator) -> "Bridge":
        return self

    def embed_x(self, x: np.ndarray) -> np.ndarray:
        return x

    def embed_y(self, y: np.ndarray) -> np.ndarray:
        return y


class Procrustes(Bridge):
    name = "procrustes"

    def fit(self, xa, ya, rng):
        self.R = procrustes(xa, ya)
        return self

    def embed_x(self, x):
        return x @ self.R


class Shuffled(Procrustes):
    name = "shuffled"

    def fit(self, xa, ya, rng):
        perm = rng.permutation(len(ya))
        return super().fit(xa, ya[perm], rng)


class RandomRotation(Procrustes):
    name = "random_rot"

    def fit(self, xa, ya, rng):
        self.R = random_orthogonal(xa.shape[1], rng)
        return self


class Identity(Bridge):
    name = "identity"


class Ridge(Bridge):
    """Unconstrained linear map with the ridge penalty chosen by efficient LOO-CV.

    No intercept: inputs are already centred and normalised by the preprocessing step.
    """

    name = "ridge"

    def __init__(self, alphas=tuple(np.logspace(-3, 3, 13))):
        self.alphas = alphas

    def fit(self, xa, ya, rng):
        model = RidgeCV(alphas=self.alphas, fit_intercept=False)
        model.fit(xa, ya)
        self.W = model.coef_.T  # (k_x, k_y)
        self.alpha_ = float(model.alpha_)
        return self

    def embed_x(self, x):
        return x @ self.W


class CCA(Bridge):
    """Regularised CCA solved in closed form.

    Cxx, Cyy get a ridge of ``reg * trace(C)/d``; the canonical directions are the
    singular vectors of Cxx^{-1/2} Cxy Cyy^{-1/2}. Keeps ``min(k, m - 1)`` components,
    because beyond that the anchors carry no correlation information.
    """

    name = "cca"

    def __init__(self, reg: float = 0.1, n_components: int | None = None):
        self.reg = reg
        self.n_components = n_components

    @staticmethod
    def _inv_sqrt(c: np.ndarray) -> np.ndarray:
        w, v = np.linalg.eigh(c)
        return (v / np.sqrt(np.clip(w, 1e-12, None))) @ v.T

    def fit(self, xa, ya, rng):
        m = len(xa)
        mx, my = xa.mean(0), ya.mean(0)
        xc, yc = xa - mx, ya - my
        cxx, cyy, cxy = xc.T @ xc / m, yc.T @ yc / m, xc.T @ yc / m
        cxx += self.reg * np.trace(cxx) / cxx.shape[0] * np.eye(cxx.shape[0])
        cyy += self.reg * np.trace(cyy) / cyy.shape[0] * np.eye(cyy.shape[0])
        wx, wy = self._inv_sqrt(cxx), self._inv_sqrt(cyy)
        u, s, vt = np.linalg.svd(wx @ cxy @ wy)
        c = self.n_components or min(xa.shape[1], ya.shape[1], max(m - 1, 1))
        self.Ax, self.Ay = wx @ u[:, :c], wy @ vt[:c].T
        self.mx, self.my, self.corrs_ = mx, my, s[:c]
        return self

    def embed_x(self, x):
        return (x - self.mx) @ self.Ax

    def embed_y(self, y):
        return (y - self.my) @ self.Ay


REGISTRY = {
    cls.name: cls for cls in (Procrustes, Ridge, CCA, RandomRotation, Shuffled, Identity)
}


def make(name: str) -> Bridge:
    return REGISTRY[name]()
