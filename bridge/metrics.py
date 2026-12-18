"""Section 4.4 metrics: retrieval, alignment scores with a permutation null, anchor
efficiency summaries, and confidence intervals."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .preprocess import l2_normalize

# --------------------------------------------------------------------------- retrieval


def _rank_stats(sim: np.ndarray):
    """For each row: number of gallery items scoring above the true match (g) and number
    tying with it (e, excluding itself). The true match's rank is uniform on
    [g + 1, g + 1 + e] under random tie-breaking, so ties count as chance, neither as
    success nor as failure."""
    true = np.diag(sim)[:, None]
    tol = 1e-9  # cosine scores equal up to float rounding count as ties
    g = (sim > true + tol).sum(axis=1)
    e = (np.abs(sim - true) <= tol).sum(axis=1) - 1
    return g, e


def temporal_matches(seq, t, tol: float) -> np.ndarray:
    """ok[i, j] = item j is an acceptable match for query i: same recording and
    |t_i - t_j| <= tol seconds. Used for temporal data, where neighbouring frames of the
    true match are near-duplicates and exact-frame recall mostly measures noise."""
    seq, t = np.asarray(seq), np.asarray(t, float)
    return (seq[:, None] == seq[None, :]) & (np.abs(t[:, None] - t[None, :]) <= tol + 1e-9)


def retrieval(zx: np.ndarray, zy: np.ndarray, ks=(1, 5, 10), ok: np.ndarray | None = None) -> dict:
    """Cosine retrieval between paired rows of ``zx`` and ``zy`` (already in one space).

    Returns Recall@k and median rank in both directions: x2y (query x, gallery y)
    and y2x. Chance Recall@1 is 1/n. Ties are broken at random (in expectation).
    """
    sim = l2_normalize(zx) @ l2_normalize(zy).T
    out = {}
    for tag, s in (("x2y", sim), ("y2x", sim.T)):
        g, e = _rank_stats(s)
        for k in ks:
            out[f"{tag}_R@{k}"] = float(np.clip((k - g) / (e + 1), 0, 1).mean())
        out[f"{tag}_medr"] = float(np.median(g + 1 + e / 2))
    out["R@1"] = 0.5 * (out["x2y_R@1"] + out["y2x_R@1"])
    out["R@5"] = 0.5 * (out["x2y_R@5"] + out["y2x_R@5"])
    # Geometric agreement: mean cosine between each bridged item and its true partner.
    # Ranking metrics forgive distortions that keep neighbours in order; this does not,
    # so it is the sharper test of "only a rotation" (H2).
    out["pair_cos"] = float(np.diag(sim).mean())
    if ok is not None:  # top-1 lands within the tolerance window of the true match
        hx = ok[np.arange(len(sim)), sim.argmax(1)].mean()
        hy = ok.T[np.arange(len(sim)), sim.T.argmax(1)].mean()
        out["R@1_tol"] = float(0.5 * (hx + hy))
    return out


# --------------------------------------------------------------------- alignment scores


def _knn_idx(z: np.ndarray, k: int) -> np.ndarray:
    z = l2_normalize(z)
    sim = z @ z.T
    np.fill_diagonal(sim, -np.inf)
    return np.argpartition(-sim, k, axis=1)[:, :k]


def mutual_knn(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    """Mutual k-NN alignment (Huh et al. 2024): mean |N_x(i) ∩ N_y(i)| / k.

    Rotation-invariant, so it needs no fitted bridge.
    """
    nx, ny = _knn_idx(x, k), _knn_idx(y, k)
    return float(np.mean([len(np.intersect1d(a, b, assume_unique=True)) / k for a, b in zip(nx, ny)]))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al. 2019) on centred features."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    return float(hsic / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))


def calibrated(score_fn, x: np.ndarray, y: np.ndarray, n_perm: int = 100, seed: int = 0) -> dict:
    """Score with a permutation null: shuffle the pairing of y and re-score.

    Reports the raw score, the null mean/std, a one-sided permutation p-value, and a
    calibrated score ``(raw - null_mean) / (1 - null_mean)`` (0 = chance, 1 = perfect).
    This follows the idea in Gröger et al. (ICML 2026) of removing what a score gives
    for unrelated pairs; check their exact definition before quoting numbers against theirs.
    """
    rng = np.random.default_rng(seed)
    raw = score_fn(x, y)
    null = np.array([score_fn(x, y[rng.permutation(len(y))]) for _ in range(n_perm)])
    mu = float(null.mean())
    return {
        "raw": float(raw),
        "null_mean": mu,
        "null_std": float(null.std(ddof=1)),
        "p": float((1 + (null >= raw).sum()) / (1 + n_perm)),
        "calibrated": float((raw - mu) / (1 - mu)) if mu < 1 else float("nan"),
    }


def subspace_error(zx: np.ndarray, zy: np.ndarray, r: int) -> float:
    """1 - mean cos^2 of the principal angles between the top-r principal subspaces of
    zx and zy (both already in one space, e.g. zx = X R). 0 = identical subspaces.

    This is the quantity a spectral-gap (Davis-Kahan) argument controls: whether the
    dominant r-dimensional structure is carried across, not whether single items match.
    """
    def top(z):
        z = z - z.mean(0)
        return np.linalg.svd(z, full_matrices=False)[2][:r].T  # (d, r) orthonormal

    cos = np.linalg.svd(top(zx).T @ top(zy), compute_uv=False)
    return float(1 - np.mean(cos ** 2))


# ------------------------------------------------------------------- anchor efficiency


def anchors_to_reach(m: np.ndarray, score: np.ndarray, target: float) -> float:
    """Smallest anchor count where ``score`` first reaches ``target``, interpolated
    linearly in log(m). Returns inf if the curve never reaches it."""
    m, score = np.asarray(m, float), np.asarray(score, float)
    order = np.argsort(m)
    m, score = m[order], score[order]
    hit = np.nonzero(score >= target)[0]
    if len(hit) == 0:
        return float("inf")
    i = hit[0]
    if i == 0:
        return float(m[0])
    lm0, lm1 = np.log(m[i - 1]), np.log(m[i])
    s0, s1 = score[i - 1], score[i]
    frac = (target - s0) / (s1 - s0) if s1 != s0 else 1.0
    return float(np.exp(lm0 + frac * (lm1 - lm0)))


def anchor_efficiency(m, score, upper: float) -> dict:
    """m50 / m80: anchors needed to reach 50 % / 80 % of the linear-map upper bound.
    AUC: area under score/upper vs log10(m), normalised to [0, 1] over the m range."""
    m, score = np.asarray(m, float), np.asarray(score, float)
    order = np.argsort(m)
    m, score = m[order], score[order]
    rel = score / upper if upper > 0 else np.full_like(score, np.nan)
    lm = np.log10(m)
    auc = float(np.trapezoid(np.clip(rel, 0, None), lm) / (lm[-1] - lm[0])) if len(m) > 1 else float("nan")
    return {
        "upper": float(upper),
        "m50": anchors_to_reach(m, score, 0.5 * upper),
        "m80": anchors_to_reach(m, score, 0.8 * upper),
        "auc": auc,
    }


# ----------------------------------------------------------------------------- stats


def mean_ci(values, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-interval over anchor draws. Returns (mean, lo, hi)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (float("nan"),) * 3
    mu = float(v.mean())
    if len(v) < 2:
        return mu, mu, mu
    half = float(stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return mu, mu - half, mu + half


def spearman(a, b) -> dict:
    res = stats.spearmanr(a, b)
    return {"rho": float(res.statistic), "p": float(res.pvalue), "n": int(len(a))}
