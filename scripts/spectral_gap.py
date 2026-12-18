"""Optional Angle A (RQ3): does a measured pair-kernel spectral gap predict alignment error?

1) Validate the estimator on a synthetic world with a known kernel:
       python scripts/spectral_gap.py synthetic --out results/spectral_synthetic
   For a range of cluster separations it compares the gap of the true latent kernel with
   the gap estimated from each sensor's observations (with bootstrap CIs), and correlates
   the gap with post-rotation retrieval error.

2) Real data (after run_study.py has produced raw.csv for the config):
       python scripts/spectral_gap.py real configs/panoptic.yaml --taus 1 2 5 --r 4 8
   Kernels per encoder pair (f, g), all non-identity by construction:
       time       T_ij = exp(-(t_i - t_j)^2 / 2 tau^2) within a sequence  (data only)
       time_feat  T ⊙ K_f ⊙ K_g, K_* Gaussian on each encoder's embeddings (data + encoders)
   Only ``time_feat`` varies across encoder pairs, so only it can predict per-pair error;
   ``time`` is reported as the dataset-level reference. Spearman is computed for each
   (kernel, tau, r) so stability across kernel choices (H3) can be read off directly.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bridge import plotting  # noqa: E402
from bridge.maps import Procrustes  # noqa: E402
from bridge.metrics import retrieval, spearman, subspace_error  # noqa: E402,F401
from bridge.preprocess import Reducer  # noqa: E402
from bridge.spectral import bootstrap_gap, eigengap, feature_kernel, synthetic_world, time_kernel  # noqa: E402
from bridge.sweep import split  # noqa: E402


def rotation_errors(x, y, r, m=100, k=16, test=300, seed=0) -> dict:
    """Instance error (1 - R@1) and subspace error (top-r principal angles) after a
    Procrustes rotation fitted on m anchors."""
    pool, te = split(len(x), test, seed)
    rng = np.random.default_rng(seed)
    anc = rng.choice(pool, m, replace=False)
    rx, ry = Reducer(k).fit(x[pool]), Reducer(k).fit(y[pool])
    b = Procrustes().fit(rx.transform(x[anc]), ry.transform(y[anc]), rng)
    zx, zy = b.embed_x(rx.transform(x[te])), ry.transform(y[te])
    return {"error": 1 - retrieval(zx, zy)["R@1"], "subspace_error": subspace_error(zx, zy, r)}


def synthetic(a):
    out = Path(a.out)
    rows = []
    for sep, seed in itertools.product(a.separations, range(a.seeds)):
        w = synthetic_world(n=a.n, n_clusters=a.clusters, separation=sep, noise=a.noise, seed=seed)
        r = w["n_clusters"]
        true = eigengap(feature_kernel(w["s"]), r)
        est = {}
        for side in ("x", "y"):
            z = w[side]
            est[side] = bootstrap_gap(lambda idx, z=z: feature_kernel(z[idx]), len(z), r,
                                      n_boot=a.boot, seed=seed)
        err = rotation_errors(w["x"], w["y"], r, seed=seed)
        rows.append({"separation": sep, "seed": seed, "true_gap": true,
                     "gap": est["x"]["gap"], "gap_lo": est["x"]["lo"], "gap_hi": est["x"]["hi"],
                     "gap_y": est["y"]["gap"], **err})
        print(f"sep {sep:4.1f} seed {seed}: true gap {true:.3f}  est x {est['x']['gap']:.3f} "
              f"[{est['x']['lo']:.3f}, {est['x']['hi']:.3f}]  est y {est['y']['gap']:.3f}  "
              f"instance error {err['error']:.3f}  subspace error {err['subspace_error']:.3f}")
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "synthetic_gaps.csv", index=False)
    rec = spearman(df.true_gap, df.gap)
    rho = spearman(df.gap, df.error)
    rho_s = spearman(df.gap, df.subspace_error)
    print(f"\nestimator recovery: Spearman(true gap, estimated gap) = {rec['rho']:.3f} (p={rec['p']:.2g})")
    print(f"RQ3 on synthetic:   Spearman(gap, instance error) = {rho['rho']:.3f} (p={rho['p']:.2g})")
    print(f"                    Spearman(gap, subspace error) = {rho_s['rho']:.3f} (p={rho_s['p']:.2g})")
    plotting.gap_vs_error(df, out / "synthetic_gap_vs_error", rho=rho,
                          title="Synthetic world: measured gap vs. instance error")
    plotting.gap_vs_error(df, out / "synthetic_gap_vs_subspace_error", y="subspace_error", rho=rho_s,
                          ylabel="Top-r subspace error (principal angles)",
                          title="Synthetic world: measured gap vs. subspace error")
    plotting.gap_vs_error(df, out / "synthetic_estimator_recovery", x="true_gap", y="gap", rho=rec,
                          xlabel="True gap (known latent kernel)",
                          ylabel="Estimated gap (from sensor x)",
                          title="Estimator recovery: true vs. estimated gap")


def real(a):
    from pairdata import Prepared
    from run_study import emb_path, load_config, pairs

    cfg = load_config(a.config)
    ds = Prepared(ROOT / cfg["data"])
    if "t" not in ds.meta:
        raise SystemExit("meta.csv has no 't' column: the time kernel needs timestamps")
    raw = pd.read_csv(ROOT / cfg["results_dir"] / cfg["name"] / "raw.csv")
    sel = raw[(raw.method == "procrustes") & (raw.m == a.m) & (raw.k == raw.k.min())]
    err = (1 - sel.groupby(["x_enc", "y_enc"])["R@1"].mean()).to_dict()

    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(ds), min(a.max_nodes, len(ds)), replace=False))
    t = ds.meta.t.values[idx]
    seq = ds.meta.seq.values[idx] if "seq" in ds.meta else None
    # The time kernel is zero across recordings, so each recording is a disconnected
    # component contributing one trivial eigenvalue 1. Count r *after* those: otherwise
    # gap(r) for r < #recordings is 0 by construction.
    n_comp = len(np.unique(seq)) if seq is not None else 1
    print(f"{n_comp} recordings -> r is offset by {n_comp} trivial eigenvalues")
    rows = []
    for tau in a.taus:
        T = time_kernel(t, tau, seq)
        for r in a.r:
            g = bootstrap_gap(lambda ii, T=T: T[np.ix_(ii, ii)], len(idx), r + n_comp, n_boot=a.boot)
            rows.append({"kernel": "time", "tau": tau, "r": r, "x_enc": "-", "y_enc": "-", **g,
                         "error": np.nan})
            print(f"time      tau={tau:<5} r={r:<3} gap {g['gap']:.4f} [{g['lo']:.4f}, {g['hi']:.4f}]")
    for xe, ye in pairs(cfg):
        if (xe, ye) not in err:
            continue
        Xall = np.load(emb_path(ROOT / cfg["emb_dir"], cfg["dataset"], cfg["x"]["slot"], xe))
        Yall = np.load(emb_path(ROOT / cfg["emb_dir"], cfg["dataset"], cfg["y"]["slot"], ye))
        X, Y = Xall[idx], Yall[idx]
        KX = feature_kernel(Reducer(64).fit(X).transform(X))
        KY = feature_kernel(Reducer(64).fit(Y).transform(Y))
        KP = KX * KY  # pair kernel in feature space: the estimator validated on synthetic worlds
        for r in a.r:
            sub = rotation_errors(Xall, Yall, r, m=a.m, k=64, test=min(500, len(Xall) // 3))["subspace_error"]
            g = bootstrap_gap(lambda ii, K=KP: K[np.ix_(ii, ii)], len(idx), r, n_boot=a.boot)
            rows.append({"kernel": "feat", "tau": 0.0, "r": r, "x_enc": xe, "y_enc": ye,
                         **g, "error": err[(xe, ye)], "subspace_error": sub})
            print(f"feat      {xe}->{ye} r={r}: gap {g['gap']:.4f} [{g['lo']:.4f}, {g['hi']:.4f}]  "
                  f"instance error {err[(xe, ye)]:.3f}  subspace error {sub:.3f}")
            for tau in a.taus:
                K = time_kernel(t, tau, seq) * KX * KY
                g = bootstrap_gap(lambda ii, K=K: K[np.ix_(ii, ii)], len(idx), r + n_comp, n_boot=a.boot)
                rows.append({"kernel": "time_feat", "tau": tau, "r": r, "x_enc": xe, "y_enc": ye,
                             **g, "error": err[(xe, ye)], "subspace_error": sub})
                print(f"time_feat {xe}->{ye} tau={tau} r={r}: gap {g['gap']:.4f}  "
                      f"instance error {err[(xe, ye)]:.3f}  subspace error {sub:.3f}")
    df = pd.DataFrame(rows)
    out = ROOT / cfg["results_dir"] / cfg["name"]
    df.to_csv(out / "spectral_gaps.csv", index=False)
    # A gap below DEGENERATE is numerical noise (the time kernel within long recordings makes a
    # chain-like graph whose leading eigenvalues all sit at ~1): such settings get no correlation.
    DEGENERATE = 1e-4
    corr = []
    for (kern, tau, r), g in df[df.kernel != "time"].groupby(["kernel", "tau", "r"]):
        if len(g) < 3:
            continue
        degenerate = bool(g.gap.median() < DEGENERATE)
        for target in ("error", "subspace_error"):
            c = {"rho": np.nan, "p": np.nan, "n": len(g)} if degenerate else spearman(g.gap, g[target])
            corr.append({"kernel": kern, "tau": tau, "r": r, "target": target,
                         "median_gap": float(g.gap.median()), "degenerate": degenerate, **c})
    corr = pd.DataFrame(corr)
    corr.to_csv(out / "spectral_correlations.csv", index=False)
    print(corr.to_string(index=False) if len(corr) else "need >= 3 encoder pairs for a correlation")
    if len(corr):
        # Plot the first (tau, r) setting for each target: choosing the best-correlating
        # setting would be selection on the outcome.
        for target, ylab in (("error", "Instance error (1 − Recall@1)"),
                             ("subspace_error", "Top-r subspace error")):
            ok = corr[(corr.target == target) & ~corr.degenerate]
            if not len(ok):
                continue
            c = ok.iloc[0]
            g = df[(df.kernel == c.kernel) & (df.tau == c.tau) & (df.r == c.r)].copy()
            g["label"] = g.x_enc + "→" + g.y_enc
            g = g.rename(columns={"lo": "gap_lo", "hi": "gap_hi"})
            plotting.gap_vs_error(g, out / "figures" / f"gap_vs_{target}_{c.kernel}_r{c.r}", y=target,
                                  label_col="label", rho=c.to_dict(), ylabel=ylab,
                                  title=f"Spectral gap vs. {target.replace('_', ' ')} ({c.kernel}, r={c.r})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--out", default=str(ROOT / "results" / "spectral_synthetic"))
    s.add_argument("--separations", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 3, 4, 6])
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--n", type=int, default=800)
    s.add_argument("--clusters", type=int, default=5)
    s.add_argument("--noise", type=float, default=0.1)
    s.add_argument("--boot", type=int, default=30)
    r = sub.add_parser("real")
    r.add_argument("config")
    r.add_argument("--taus", type=float, nargs="+", default=[1.0, 2.0, 5.0])
    r.add_argument("--r", type=int, nargs="+", default=[4, 8],
                   help="gap index counted after the one trivial eigenvalue per recording")
    r.add_argument("--m", type=int, default=100, help="anchor count whose error is predicted")
    r.add_argument("--max-nodes", type=int, default=1500)
    r.add_argument("--boot", type=int, default=50)
    a = ap.parse_args(argv)
    synthetic(a) if a.cmd == "synthetic" else real(a)


if __name__ == "__main__":
    main()
