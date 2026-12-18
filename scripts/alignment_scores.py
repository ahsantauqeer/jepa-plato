"""Table 3: raw vs permutation-calibrated alignment scores (mutual kNN, linear CKA).

    python scripts/alignment_scores.py configs/pilot_coco.yaml --n 1000 --perms 200

Scores are computed on the same held-out test pairs the sweep uses, after the same
preprocessing (pool-fitted PCA to k). Both scores are rotation-invariant, so no bridge
is fitted here. ``--n`` matters: "Back into Plato's Cave" reports mutual kNN drifts with
sample size, so run more than one n (e.g. 500, 1000, 4000) before reading too much into it.
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bridge.metrics import calibrated, linear_cka, mutual_knn  # noqa: E402
from bridge.preprocess import Reducer  # noqa: E402
from bridge.sweep import split  # noqa: E402
from run_study import emb_path, load_config, load_labels_groups, pairs  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, nargs="+", default=[1000])
    ap.add_argument("--k", type=int, default=None, help="PCA dim (default: smallest k in config)")
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--perms", type=int, default=200)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    sw = cfg["sweep"]
    k = a.k or min(sw.get("ks", [64]))
    _, groups = load_labels_groups(cfg)
    rows = []
    for xe, ye in pairs(cfg):
        px = emb_path(ROOT / cfg["emb_dir"], cfg["dataset"], cfg["x"]["slot"], xe)
        py = emb_path(ROOT / cfg["emb_dir"], cfg["dataset"], cfg["y"]["slot"], ye)
        if not (px.exists() and py.exists()):
            continue
        X, Y = np.load(px), np.load(py)
        for n in a.n:
            pool, test = split(len(X), min(n, len(X) - 1), sw.get("seed", 0), groups)
            xt = Reducer(k).fit(X[pool]).transform(X[test])
            yt = Reducer(k).fit(Y[pool]).transform(Y[test])
            for name, fn in (("mutual_knn", partial(mutual_knn, k=a.knn)), ("cka", linear_cka)):
                res = calibrated(fn, xt, yt, n_perm=a.perms)
                rows.append({"x_enc": xe, "y_enc": ye, "n": len(test), "k": k, "score": name, **res})
                print(f"{xe:>14} -> {ye:<14} n={len(test):<5} {name:<10} raw {res['raw']:.4f}  "
                      f"null {res['null_mean']:.4f}  calibrated {res['calibrated']:.4f}  p {res['p']:.3g}")
    out = ROOT / cfg["results_dir"] / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "alignment_scores.csv", index=False)
    print(f"saved {out / 'alignment_scores.csv'}")


if __name__ == "__main__":
    main()
