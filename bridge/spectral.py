"""Optional Angle A: an empirical spectral gap of the pair kernel.

The rebuttal (Li, arXiv:2611.16182) notes that when positive pairs are *exactly* the
same state, the pair kernel is the identity and its spectral gap vanishes. Here the
kernel is built from real structure instead:

* ``time_kernel``    - synchronized frames are the same state, and neighbouring
                       timestamps of the same sequence are partially positive
                       (Gaussian in time, bandwidth ``tau``). Non-identity by construction.
* ``feature_kernel`` - Gaussian kernel on observed features (for synthetic validation).

The gap is read off the normalised operator  D^{-1/2} K D^{-1/2}  (eigenvalues in
[-1, 1], top one = 1): ``gap(r) = lambda_r - lambda_{r+1}`` (1-based). Everything here
yields *empirical* quantities to correlate with alignment error, not a proof.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

# ------------------------------------------------------------------------- kernels


def time_kernel(t: np.ndarray, tau: float, seq: np.ndarray | None = None) -> np.ndarray:
    """K_ij = exp(-(t_i - t_j)^2 / 2 tau^2) within a sequence, 0 across sequences."""
    t = np.asarray(t, float)
    K = np.exp(-((t[:, None] - t[None, :]) ** 2) / (2 * tau**2))
    if seq is not None:
        seq = np.asarray(seq)
        K *= seq[:, None] == seq[None, :]
    return K


def feature_kernel(z: np.ndarray, knn: int = 7, bandwidth: float | None = None) -> np.ndarray:
    """Gaussian kernel on features.

    Default: self-tuning bandwidths (Zelnik-Manor & Perona 2004), sigma_i = distance from
    i to its ``knn``-th neighbour, K_ij = exp(-d_ij^2 / (sigma_i sigma_j)). Scale-free, so
    the same estimator applies to latent states and to any encoder's embeddings. A global
    median bandwidth is *not* used: it grows with cluster separation and washes out the
    block structure whose gap is being measured. Pass ``bandwidth`` for a fixed global one.
    """
    d2 = cdist(z, z, "sqeuclidean")
    if bandwidth is not None:
        return np.exp(-d2 / (2 * bandwidth**2))
    sig = np.sqrt(np.partition(d2, knn, axis=1)[:, knn]) + 1e-12
    return np.exp(-d2 / (sig[:, None] * sig[None, :]))


def normalized_spectrum(K: np.ndarray) -> np.ndarray:
    """Eigenvalues of D^{-1/2} K D^{-1/2}, sorted descending."""
    d = K.sum(1)
    inv = 1.0 / np.sqrt(np.clip(d, 1e-12, None))
    A = K * inv[:, None] * inv[None, :]
    return np.sort(np.linalg.eigvalsh((A + A.T) / 2))[::-1]


def eigengap(K: np.ndarray, r: int) -> float:
    """lambda_r - lambda_{r+1} of the normalised operator (1-based r)."""
    ev = normalized_spectrum(K)
    return float(ev[r - 1] - ev[r])


def bootstrap_gap(build_kernel, n: int, r: int, n_boot: int = 200, frac: float = 0.8,
                  seed: int = 0) -> dict:
    """CI for the gap by node subsampling (without replacement: duplicate nodes would
    create artificial exact-same-state pairs, the very case the rebuttal flags).

    ``build_kernel(idx)`` must return the kernel restricted to nodes ``idx``.
    """
    rng = np.random.default_rng(seed)
    full = eigengap(build_kernel(np.arange(n)), r)
    size = max(int(frac * n), r + 2)
    boots = np.array([eigengap(build_kernel(np.sort(rng.choice(n, size, replace=False))), r)
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"gap": full, "lo": float(lo), "hi": float(hi), "boot_mean": float(boots.mean())}


# ------------------------------------------------------------------- synthetic world


def synthetic_world(n: int = 1000, n_clusters: int = 5, latent_dim: int = 8,
                    separation: float = 3.0, noise: float = 0.1, dx: int = 64, dy: int = 48,
                    nonlinear: bool = True, seed: int = 0) -> dict:
    """A world of latent states s, rendered by two different sensors x and y.

    * states: a sticky random walk over ``n_clusters`` regimes, so samples carry
      timestamps ``t`` and temporal structure, like a real recording;
    * sensors: two independent random maps (optionally through tanh) plus noise.

    ``separation`` controls the true spectral gap at r = n_clusters (larger = bigger
    gap), which the estimator should recover from the observations.
    """
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, latent_dim)) * separation
    regime = np.empty(n, int)
    regime[0] = rng.integers(n_clusters)
    for i in range(1, n):
        regime[i] = regime[i - 1] if rng.random() < 0.97 else rng.integers(n_clusters)
    s = centers[regime] + rng.standard_normal((n, latent_dim))
    A = rng.standard_normal((latent_dim, dx)) / np.sqrt(latent_dim)
    B = rng.standard_normal((latent_dim, dy)) / np.sqrt(latent_dim)
    fx, fy = s @ A, s @ B
    if nonlinear:  # scale first so tanh stays mild at every separation (no saturation)
        fx, fy = np.tanh(fx / fx.std()), np.tanh(fy / fy.std())
    x = fx + noise * rng.standard_normal(fx.shape)
    y = fy + noise * rng.standard_normal(fy.shape)
    return {"s": s, "x": x, "y": y, "t": np.arange(n, dtype=float), "regime": regime,
            "n_clusters": n_clusters}
