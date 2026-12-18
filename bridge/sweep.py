"""Steps 4-6: the anchor sweep.

For one encoder pair (X from modality 1, Y from modality 2, rows paired):

1. Hold out a fixed test set (same for every draw, so curves are comparable).
2. For each k, each anchor count m and each of ``draws`` random anchor draws:
   preprocess, fit every bridge on the m anchors, evaluate retrieval on the test set.
3. Return one row per (k, m, draw, method). Summaries and CIs are computed later from
   these rows (``summarize``), so nothing is averaged away before it is saved.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import maps
from .metrics import anchor_efficiency, mean_ci, retrieval
from .preprocess import Reducer, centre_normalize
from .transfer import transfer_accuracy

DEFAULT_ANCHORS = (10, 25, 50, 100, 250, 500, 1000, 2500)
DEFAULT_METHODS = ("procrustes", "ridge", "cca", "random_rot", "shuffled", "identity")


@dataclass
class SweepConfig:
    anchors: tuple = DEFAULT_ANCHORS
    ks: tuple = (64, 128, 256)
    draws: int = 20
    methods: tuple = DEFAULT_METHODS
    test_size: int = 1000
    pca_fit: str = "pool"  # "pool" | "anchors"  (see preprocess.py)
    seed: int = 0
    split: str = "random"      # "random" | "block" (hold out whole time blocks; needs groups)
    block_seconds: float = 30.0
    match_seconds: float | None = None  # if set (and times given): also report R@1_tol
    tags: dict = field(default_factory=dict)  # copied into every row (dataset, encoders...)


def split(n: int, test_size: int, seed: int, groups: np.ndarray | None = None):
    """Fixed (pool, test) index split.

    With ``groups`` (e.g. one id per 30 s block of one recording), whole groups go to the
    test set until it holds at least ``test_size`` rows, so no test item has a near-duplicate
    neighbour frame among the anchors.
    """
    if test_size >= n:
        raise ValueError(f"test_size={test_size} leaves no anchor pool (n={n})")
    rng = np.random.default_rng(seed)
    if groups is None:
        perm = rng.permutation(n)
        return np.sort(perm[test_size:]), np.sort(perm[:test_size])
    groups = np.asarray(groups)
    is_test = np.zeros(n, bool)
    for g in rng.permutation(np.unique(groups)):
        if is_test.sum() >= test_size:
            break
        is_test |= groups == g
    return np.nonzero(~is_test)[0], np.nonzero(is_test)[0]


def time_blocks(meta: pd.DataFrame, block_seconds: float) -> np.ndarray:
    """Group id per row: recording (``seq``) x floor(t / block_seconds)."""
    seq = meta["seq"].astype(str) if "seq" in meta else pd.Series("0", index=meta.index)
    return (seq + ":" + (meta["t"] // block_seconds).astype(int).astype(str)).values


def run_sweep(X: np.ndarray, Y: np.ndarray, cfg: SweepConfig, labels: np.ndarray | None = None,
              verbose: bool = True, groups: np.ndarray | None = None,
              times: tuple | None = None) -> pd.DataFrame:
    """``times`` = (seq, t) arrays per row; with ``cfg.match_seconds`` it adds R@1_tol."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    if len(X) != len(Y):
        raise ValueError(f"X and Y must be paired: {len(X)} vs {len(Y)} rows")
    if cfg.split == "block" and groups is None:
        raise ValueError("split='block' needs groups (see time_blocks)")
    pool, test = split(len(X), cfg.test_size, cfg.seed, groups if cfg.split == "block" else None)
    ok = None
    if cfg.match_seconds is not None and times is not None:
        from .metrics import temporal_matches

        ok = temporal_matches(np.asarray(times[0])[test], np.asarray(times[1])[test], cfg.match_seconds)
    rows = []
    t0 = time.time()

    # Identity control lives in the raw space and does not depend on k, m or the draw.
    ident = None
    if "identity" in cfg.methods and X.shape[1] == Y.shape[1]:
        ident = retrieval(centre_normalize(X[test], X[pool]), centre_normalize(Y[test], Y[pool]), ok=ok)

    for k in cfg.ks:
        if cfg.pca_fit == "pool":
            rx, ry = Reducer(k).fit(X[pool]), Reducer(k).fit(Y[pool])
            Xp_all, Yp_all = rx.transform(X), ry.transform(Y)
        for m in cfg.anchors:
            if m > len(pool):
                continue
            for d in range(cfg.draws):
                rng = np.random.default_rng([cfg.seed, k, m, d])
                anc = rng.choice(pool, size=m, replace=False)
                if cfg.pca_fit == "anchors":
                    rx, ry = Reducer(k).fit(X[anc]), Reducer(k).fit(Y[anc])
                    k_eff = min(rx.k_eff, ry.k_eff)
                    xa, ya = rx.transform(X[anc])[:, :k_eff], ry.transform(Y[anc])[:, :k_eff]
                    xt, yt = rx.transform(X[test])[:, :k_eff], ry.transform(Y[test])[:, :k_eff]
                else:
                    k_eff = min(rx.k_eff, ry.k_eff)
                    xa, ya = Xp_all[anc][:, :k_eff], Yp_all[anc][:, :k_eff]
                    xt, yt = Xp_all[test][:, :k_eff], Yp_all[test][:, :k_eff]

                for name in cfg.methods:
                    base = {**cfg.tags, "k": k, "k_eff": k_eff, "m": m, "draw": d, "method": name,
                            "n_test": len(test), "pca_fit": cfg.pca_fit}
                    if name == "identity":
                        if ident is not None:
                            rows.append({**base, **ident})
                        continue
                    b = maps.make(name).fit(xa, ya, rng)
                    res = retrieval(b.embed_x(xt), b.embed_y(yt), ok=ok)
                    # Downstream transfer (pool mode only): a classifier trained on
                    # modality-2 pool embeddings is applied to bridged modality-1 test items.
                    if (labels is not None and cfg.pca_fit == "pool"
                            and name in ("procrustes", "ridge", "cca", "random_rot")):
                        res.update(transfer_accuracy(
                            b, xt, Yp_all[pool][:, :k_eff], yt, labels[test], labels[pool]))
                    if name == "ridge":
                        res["alpha"] = b.alpha_
                    rows.append({**base, **res})
            if verbose:
                print(f"  k={k:<4d} m={m:<5d} done  ({time.time() - t0:6.1f}s)", flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, metric: str = "R@1", group=("k", "method", "m")) -> pd.DataFrame:
    """Mean and 95 % CI of ``metric`` over draws."""
    extra = [c for c in ("dataset", "x_enc", "y_enc", "pca_fit") if c in df.columns]
    keys = list(extra) + list(group)
    out = []
    for key, g in df.groupby(keys, dropna=False):
        mu, lo, hi = mean_ci(g[metric])
        out.append({**dict(zip(keys, key)), "metric": metric, "mean": mu, "lo": lo, "hi": hi,
                    "n_draws": len(g)})
    return pd.DataFrame(out)


def efficiency_table(df: pd.DataFrame, metric: str = "R@1", method: str = "procrustes",
                     upper_methods=("ridge", "procrustes", "cca")) -> pd.DataFrame:
    """Table 1: m50 / m80 / AUC of ``method`` relative to the best linear-bridge plateau:
    the highest mean score among ``upper_methods`` at the largest m, per pair and k.

    Ridge alone is not a safe upper bound: on real data (COCO, GPT-2 text) it scored below
    the rotation on Recall@1, because least-squares shrinkage hurts ranking. ``upper_by``
    records which method set the bound."""
    s = summarize(df, metric)
    keys = [c for c in ("dataset", "x_enc", "y_enc", "pca_fit", "k") if c in s.columns]
    out = []
    for key, g in s.groupby(keys, dropna=False):
        cur = g[g.method == method].sort_values("m")
        last = g[(g.m == g.m.max()) & g.method.isin(upper_methods)]
        if cur.empty or last.empty:
            continue
        best = last.loc[last["mean"].idxmax()]
        upper = float(best["mean"])
        eff = anchor_efficiency(cur["m"].values, cur["mean"].values, upper)
        eff["upper_by"] = best.method
        eff["final"] = float(cur["mean"].iloc[-1])
        eff["final/upper"] = eff["final"] / upper if upper > 0 else float("nan")
        out.append({**dict(zip(keys, key)), "method": method, **eff})
    return pd.DataFrame(out)


def config_dict(cfg: SweepConfig) -> dict:
    return asdict(cfg)
