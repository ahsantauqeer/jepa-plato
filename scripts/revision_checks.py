"""Numbers added in the revision that are computed from existing results (no new runs).

1. Panoptic same-encoder identity control vs. fitted rotation / ridge (R@1_tol, pair_cos).
2. EPIC video->IMU: paired comparison over anchor draws, V-JEPA 2 vs. VideoMAE and DINOv2.
3. Synthetic spectral validation: Spearman rho excluding the largest-gap worlds.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R = Path(__file__).resolve().parents[1] / "results"


def panoptic_identity():
    r = pd.read_csv(R / "panoptic" / "raw.csv")
    r = r[r.x_enc == r.y_enc]
    m = r[r.method != "identity"].m.max()
    out = []
    for enc, g in r.groupby("x_enc"):
        row = {"encoder": enc}
        idt = g[g.method == "identity"]
        row["identity_R@1_tol"] = idt["R@1_tol"].mean()
        row["identity_pair_cos"] = idt["pair_cos"].mean()
        for k in (64, 128):
            for meth in ("procrustes", "ridge"):
                s = g[(g.method == meth) & (g.k == k) & (g.m == m)]
                row[f"{meth}_k{k}_R@1_tol"] = s["R@1_tol"].mean()
        out.append(row)
    print(f"\n[1] Panoptic same-encoder, m = {m}")
    print(pd.DataFrame(out).round(3).to_string(index=False))


def epic_paired(k=128):
    r = pd.read_csv(R / "epic_video_imu" / "raw.csv")
    r = r[(r.method == "procrustes") & (r.k == k)]
    m = r.m.max()
    r = r[r.m == m]
    print(f"\n[2] EPIC video->IMU, rotation R@1_tol, k = {k}, m = {m}, paired over draws")
    for imu in sorted(r.y_enc.unique()):
        base = r[(r.x_enc == "vjepa2_l") & (r.y_enc == imu)].set_index("draw")["R@1_tol"]
        for other in ("videomae_b", "dinov2_b14_frames"):
            o = r[(r.x_enc == other) & (r.y_enc == imu)].set_index("draw")["R@1_tol"]
            if o.empty:
                cands = [e for e in r.x_enc.unique() if e.startswith(other.split("_")[0])]
                o = r[(r.x_enc == cands[0]) & (r.y_enc == imu)].set_index("draw")["R@1_tol"]
                other = cands[0]
            d = (base - o).dropna()
            t = stats.ttest_rel(base[d.index], o[d.index])
            w = stats.wilcoxon(d) if (d != 0).any() else None
            print(f"  {imu:12s} V-JEPA2 {base.mean():.3f} vs {other:18s} {o.mean():.3f}  "
                  f"diff {d.mean():+.3f}  n={len(d)}  wins {int((d > 0).sum())}/{len(d)}  "
                  f"paired t p={t.pvalue:.2g}  Wilcoxon p={w.pvalue if w else float('nan'):.2g}")


def synthetic_trim():
    s = pd.read_csv(R / "spectral_synthetic" / "synthetic_gaps.csv")
    print(f"\n[3] Synthetic worlds: n = {len(s)}; gap quantiles "
          f"{np.round(s.gap.quantile([0, .25, .5, .75, 1]).values, 4).tolist()}")
    for drop in (0, 3, 6):
        t = s.sort_values("gap").iloc[: len(s) - drop]
        a = stats.spearmanr(t.true_gap, t.gap)
        b = stats.spearmanr(t.gap, t.subspace_error)
        c = stats.spearmanr(t.gap, t.error)
        print(f"  drop {drop} largest-gap worlds (n={len(t)}): recovery rho={a.statistic:+.2f} "
              f"(p={a.pvalue:.2g}); subspace rho={b.statistic:+.2f} (p={b.pvalue:.2g}); "
              f"instance rho={c.statistic:+.2f} (p={c.pvalue:.2g})")
    print("  worlds by separation:", s.groupby("separation").gap.median().round(4).to_dict())


if __name__ == "__main__":
    panoptic_identity()
    epic_paired()
    synthetic_trim()
