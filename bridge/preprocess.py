"""Step 3 of the pipeline: centre, L2-normalise and reduce both embedding sets to a
common dimension k.

Leakage rules
-------------
Nothing fitted here may see the held-out test pairs. Two PCA modes are offered:

* ``pca_fit="pool"`` (default): the mean and PCA basis of each modality are fitted on
  that modality's *unpaired* training pool (every non-test sample). This uses no pairing
  information, so it cannot leak alignment, and it lets k exceed the anchor count m.
* ``pca_fit="anchors"``: mean and PCA are fitted on the m anchors only, as the strictest
  reading of the plan. The effective dimension is then ``min(k, m - 1)``, so at small m
  every method is working in a tiny space. Report which mode a figure uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def l2_normalize(z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + eps)


@dataclass
class Reducer:
    """Centre -> L2 -> PCA(k) -> L2, with every statistic fitted on ``fit_data`` only."""

    k: int
    mean_: np.ndarray | None = None
    components_: np.ndarray | None = None  # (d, k_eff)
    pca_mean_: np.ndarray | None = None

    def fit(self, z: np.ndarray) -> "Reducer":
        z = np.asarray(z, dtype=np.float64)
        self.mean_ = z.mean(axis=0)
        zn = l2_normalize(z - self.mean_)
        self.pca_mean_ = zn.mean(axis=0)
        zc = zn - self.pca_mean_
        k_eff = int(min(self.k, zc.shape[1], max(zc.shape[0] - 1, 1)))
        # Thin SVD on the smaller side is cheaper for d >> n or n >> d.
        _, _, vt = np.linalg.svd(zc, full_matrices=False)
        self.components_ = vt[:k_eff].T
        return self

    @property
    def k_eff(self) -> int:
        assert self.components_ is not None
        return self.components_.shape[1]

    def transform(self, z: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None, "fit first"
        zn = l2_normalize(np.asarray(z, dtype=np.float64) - self.mean_)
        return l2_normalize((zn - self.pca_mean_) @ self.components_)


def centre_normalize(z: np.ndarray, fit_data: np.ndarray) -> np.ndarray:
    """Centre with ``fit_data``'s mean and L2-normalise, without reducing dimension.

    Used by the identity control, which only makes sense in the raw space when both
    encoders share a dimension (e.g. CLIP image vs CLIP text projections).
    """
    return l2_normalize(np.asarray(z, dtype=np.float64) - np.asarray(fit_data).mean(axis=0))


def match_dims(xa: np.ndarray, ya: np.ndarray, *others: np.ndarray):
    """Zero-pad the smaller side so both spaces have the same width.

    Only needed in ``anchors`` mode when the two reducers end with different k_eff,
    which cannot happen with equal m, but keeps the code safe for odd inputs.
    """
    d = max(xa.shape[1], ya.shape[1])

    def pad(a):
        return a if a.shape[1] == d else np.pad(a, ((0, 0), (0, d - a.shape[1])))

    return tuple(pad(a) for a in (xa, ya, *others))
