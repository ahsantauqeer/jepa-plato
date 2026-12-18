"""Correctness checks with known answers. Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bridge import maps  # noqa: E402
from bridge.metrics import (anchor_efficiency, anchors_to_reach, calibrated, linear_cka,  # noqa: E402
                            mean_ci, mutual_knn, retrieval)
from bridge.preprocess import Reducer  # noqa: E402
from bridge.spectral import eigengap, feature_kernel, synthetic_world, time_kernel  # noqa: E402
from bridge.sweep import SweepConfig, efficiency_table, run_sweep, split, summarize  # noqa: E402

rng = np.random.default_rng(0)


def test_procrustes_recovers_exact_rotation():
    x = rng.standard_normal((200, 16))
    Q = maps.random_orthogonal(16, rng)
    R = maps.procrustes(x, x @ Q)
    assert np.allclose(R, Q, atol=1e-8)
    assert np.allclose(R.T @ R, np.eye(16), atol=1e-10)


def test_random_orthogonal_is_orthogonal():
    Q = maps.random_orthogonal(32, rng)
    assert np.allclose(Q @ Q.T, np.eye(32), atol=1e-10)


def test_retrieval_perfect_and_chance():
    z = rng.standard_normal((300, 8))
    r = retrieval(z, z)
    assert r["R@1"] == 1.0 and r["x2y_medr"] == 1.0
    const = np.ones((300, 8))
    assert retrieval(const, const)["R@1"] == pytest.approx(1 / 300)  # all tied = chance


def test_reducer_has_no_test_leakage():
    pool, test = rng.standard_normal((500, 40)), rng.standard_normal((100, 40)) + 5
    r = Reducer(10).fit(pool)
    r2 = Reducer(10).fit(pool)
    assert np.allclose(r.transform(test), r2.transform(test))
    assert np.allclose(np.linalg.norm(r.transform(test), axis=1), 1)
    assert Reducer(64).fit(pool[:20]).k_eff == 19  # anchors mode caps at m - 1


def test_methods_on_rotated_data():
    x = rng.standard_normal((1200, 24))
    y = x @ maps.random_orthogonal(24, rng) + 0.01 * rng.standard_normal((1200, 24))
    xa, ya, xt, yt = x[:200], y[:200], x[200:], y[200:]
    for name, lo, hi in [("procrustes", 0.95, 1.0), ("ridge", 0.95, 1.0), ("cca", 0.9, 1.0),
                         ("random_rot", 0.0, 0.05), ("shuffled", 0.0, 0.05)]:
        b = maps.make(name).fit(xa, ya, rng)
        r1 = retrieval(b.embed_x(xt), b.embed_y(yt))["R@1"]
        assert lo <= r1 <= hi, (name, r1)


def test_ridge_beats_rotation_on_general_linear_map():
    x = rng.standard_normal((1500, 16))
    M = rng.standard_normal((16, 16)) * np.linspace(0.2, 3, 16)
    y = x @ M + 1.0 * rng.standard_normal((1500, 16))
    xa, ya, xt, yt = x[:1000], y[:1000], x[1000:], y[1000:]
    rot = maps.make("procrustes").fit(xa, ya, rng)
    rid = maps.make("ridge").fit(xa, ya, rng)
    r_rot, r_rid = retrieval(rot.embed_x(xt), yt)["R@1"], retrieval(rid.embed_x(xt), yt)["R@1"]
    assert r_rid > r_rot + 0.05, (r_rid, r_rot)


def test_alignment_scores_and_calibration():
    x = rng.standard_normal((300, 10))
    y = x @ maps.random_orthogonal(10, rng)
    assert mutual_knn(x, y, k=5) == pytest.approx(1.0)
    assert linear_cka(x, y) == pytest.approx(1.0)
    c = calibrated(linear_cka, x, rng.standard_normal((300, 10)), n_perm=30)
    assert c["p"] > 0.01 and abs(c["calibrated"]) < 0.2
    c2 = calibrated(lambda a, b: mutual_knn(a, b, 5), x, y, n_perm=30)
    assert c2["calibrated"] > 0.9 and c2["p"] < 0.05


def test_anchor_efficiency_interpolation():
    m = np.array([10, 100, 1000])
    s = np.array([0.1, 0.5, 0.9])
    assert anchors_to_reach(m, s, 0.5) == pytest.approx(100)
    assert anchors_to_reach(m, s, 0.3) == pytest.approx(10 ** 1.5)
    assert anchors_to_reach(m, s, 0.95) == float("inf")
    e = anchor_efficiency(m, s, upper=1.0)
    assert e["m50"] == pytest.approx(100) and 0 < e["auc"] < 1


def test_mean_ci():
    mu, lo, hi = mean_ci([1, 2, 3, 4, 5])
    assert mu == 3 and lo < 3 < hi


def test_split_is_disjoint_and_stable():
    p, t = split(100, 20, 0)
    assert len(np.intersect1d(p, t)) == 0 and len(p) + len(t) == 100
    p2, t2 = split(100, 20, 0)
    assert np.array_equal(t, t2)


@pytest.mark.parametrize("pca_fit", ["pool", "anchors"])
def test_sweep_end_to_end(pca_fit):
    x = rng.standard_normal((800, 30))
    y = np.c_[x @ maps.random_orthogonal(30, rng), rng.standard_normal((800, 10))]
    labels = (x[:, 0] > 0).astype(int)
    cfg = SweepConfig(anchors=(10, 50, 200), ks=(16,), draws=3, test_size=200, pca_fit=pca_fit,
                      tags={"x_enc": "a", "y_enc": "b"})
    df = run_sweep(x, y, cfg, labels=labels, verbose=False)
    assert set(df.method) == {"procrustes", "ridge", "cca", "random_rot", "shuffled"}  # dims differ: no identity
    s = summarize(df)
    rot = s[(s.method == "procrustes")].sort_values("m")["mean"].values
    assert rot[-1] > rot[0]  # more anchors help
    assert s[s.method == "shuffled"]["mean"].max() < 0.1
    assert not efficiency_table(df).empty
    if pca_fit == "pool":
        assert df.dropna(subset=["tr_cross"]).tr_cross.mean() > 0.6


def test_spectral_gap_grows_with_cluster_separation():
    gaps = []
    for sep in (0.3, 4.0):
        w = synthetic_world(n=300, n_clusters=4, separation=sep, seed=1)
        gaps.append(eigengap(feature_kernel(w["s"]), 4))
    assert gaps[1] > gaps[0]
    K = time_kernel(np.arange(50.0), 2.0, seq=np.repeat([0, 1], 25))
    assert K[0, 30] == 0 and K[0, 1] > 0.8


def test_block_split_keeps_groups_whole():
    import pandas as pd
    from bridge.sweep import time_blocks
    meta = pd.DataFrame({"seq": ["a"] * 100 + ["b"] * 100, "t": list(range(100)) * 2})
    g = time_blocks(meta, 10)
    pool, test = split(200, 50, 0, g)
    assert len(test) >= 50 and len(np.intersect1d(pool, test)) == 0
    assert not set(g[pool]) & set(g[test])  # no block is split across pool and test


def test_subspace_error():
    from bridge.metrics import subspace_error
    z = rng.standard_normal((400, 12)) * np.r_[np.full(3, 5.0), np.ones(9)]
    assert subspace_error(z, z @ maps.random_orthogonal(12, rng), 3) > 0.3   # rotated: differs
    assert subspace_error(z, z + 0.01 * rng.standard_normal(z.shape), 3) < 0.01


def test_tolerant_recall():
    from bridge.metrics import temporal_matches
    z = rng.standard_normal((50, 8))
    zy = np.roll(z, 1, axis=0)  # every query's best match is its neighbour in time
    ok = temporal_matches(np.zeros(50), np.arange(50.0), tol=1.0)
    r = retrieval(z, zy, ok=ok)
    assert r["R@1"] < 0.1 and r["R@1_tol"] > 0.9
