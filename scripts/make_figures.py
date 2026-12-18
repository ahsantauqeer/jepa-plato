"""Tables and figures from a study's raw.csv (re-runnable without re-sweeping).

    python scripts/make_figures.py results/pilot_coco

Writes summary.csv (mean + 95 % CI per k/method/m), efficiency.csv (Table 1: m50, m80,
AUC), transfer.csv (Table 2, when labels were used), figures/*.png|pdf and report.md
with the go/no-go reading for the pilot.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bridge import plotting  # noqa: E402
from bridge.metrics import mean_ci  # noqa: E402
from bridge.sweep import efficiency_table, summarize  # noqa: E402
from encoders.registry import families  # noqa: E402


def _fmt_m(v: float) -> str:
    return "never" if not np.isfinite(v) else f"{v:.0f}"


def build_all(out_dir: Path, cfg: dict | None = None) -> None:
    out_dir = Path(out_dir)
    if cfg is None:
        cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(out_dir / "raw.csv")
    summ = summarize(raw, "R@1")
    summ.to_csv(out_dir / "summary.csv", index=False)
    eff = efficiency_table(raw, "R@1")
    eff.to_csv(out_dir / "efficiency.csv", index=False)
    fams = families()
    figs = out_dir / "figures"
    n_test = int(raw.n_test.iloc[0])
    lines = [f"# {cfg.get('name', out_dir.name)}", "",
             f"Dataset `{cfg.get('dataset')}`, {cfg['x']['slot']} → {cfg['y']['slot']}, "
             f"test gallery n = {n_test} (chance R@1 = {1 / n_test:.4f}), "
             f"PCA fitted on `{raw.pca_fit.iloc[0]}`, {raw.draw.nunique()} anchor draws per point.", ""]

    # Fig. 2: one panel per (y encoder, k), one line per x encoder.
    for (ye, k), g in summ.groupby(["y_enc", "k"]):
        plotting.anchor_curves(g, figs / f"anchor_curves__{ye}__k{k}", fams, series="x_enc",
                               chance=1 / n_test, title=f"Rotation bridge to {ye}  (k = {k})")
    # Fig. 3: methods side by side at a mid anchor count.
    m_mid = 100 if 100 in set(summ.m) else int(sorted(summ.m.unique())[len(summ.m.unique()) // 2])
    s3 = summ.assign(pair=summ.x_enc + " → " + summ.y_enc)
    for k, g in s3.groupby("k"):
        plotting.method_comparison(g, figs / f"methods__m{m_mid}__k{k}", m=m_mid,
                                   title=f"Rotation vs. linear map vs. controls (k = {k})")

    # Table 1 in the report.
    lines += ["## Anchor efficiency (Table 1)", "",
              "Rotation (Procrustes) R@1 relative to the best linear-bridge plateau (max of rotation, ridge, CCA at the largest m; `set by` names it).", "",
              "| x encoder | y encoder | k | plateau R@1 | set by | rotation final R@1 | final/plateau | m50 | m80 | AUC |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in eff.sort_values(["y_enc", "k", "auc"], ascending=[True, True, False]).iterrows():
        lines.append(f"| {r.x_enc} | {r.y_enc} | {r.k} | {r.upper:.3f} | {r.upper_by} | {r.final:.3f} | "
                     f"{r['final/upper']:.2f} | {_fmt_m(r.m50)} | {_fmt_m(r.m80)} | {r.auc:.3f} |")

    # Controls at m_mid.
    lines += ["", f"## Methods and controls at m = {m_mid} (mean R@1, 95 % CI)", "",
              "| x encoder | y encoder | k | " + " | ".join(plotting.METHOD_LABEL[m] for m in
                                                          ["procrustes", "ridge", "cca", "random_rot",
                                                           "shuffled", "identity"]) + " |",
              "|---|---|---|" + "---|" * 6]
    for (xe, ye, k), g in summ[summ.m == m_mid].groupby(["x_enc", "y_enc", "k"]):
        cells = []
        for meth in ["procrustes", "ridge", "cca", "random_rot", "shuffled", "identity"]:
            r = g[g.method == meth]
            cells.append("–" if r.empty else f"{r['mean'].iloc[0]:.3f} [{r.lo.iloc[0]:.3f}, {r.hi.iloc[0]:.3f}]")
        lines.append(f"| {xe} | {ye} | {k} | " + " | ".join(cells) + " |")

    # H2: is a rotation enough? Rotation vs linear map at the largest m, on a ranking
    # metric (R@1) and on a geometric one (pair_cos).
    if "pair_cos" in raw.columns:
        m_max = int(raw.m.max())
        sub = raw[(raw.m == m_max) & raw.method.isin(["procrustes", "ridge"])]
        agg = sub.groupby(["x_enc", "y_enc", "k", "method"])[["R@1", "pair_cos"]].mean().unstack("method")
        lines += ["", f"## Is a rotation enough? (H2, m = {m_max})", "",
                  "Ratio = rotation / linear map. Recall is forgiving of distortions that keep "
                  "neighbour order; pair_cos (mean cosine to the true partner) is not.", "",
                  "| x encoder | y encoder | k | R@1 rot | R@1 linear | ratio | pair_cos rot | pair_cos linear | ratio |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for (xe, ye, k), r in agg.iterrows():
            r1r, r1l = r[("R@1", "procrustes")], r[("R@1", "ridge")]
            pcr, pcl = r[("pair_cos", "procrustes")], r[("pair_cos", "ridge")]
            lines.append(f"| {xe} | {ye} | {k} | {r1r:.3f} | {r1l:.3f} | {r1r / r1l:.2f} | "
                         f"{pcr:.3f} | {pcl:.3f} | {pcr / pcl:.2f} |")

    # Temporal data: recall with a tolerance window (see bridge.metrics.temporal_matches).
    if "R@1_tol" in raw.columns and raw["R@1_tol"].notna().any():
        tol_s = cfg.get("sweep", {}).get("match_seconds")
        st = summarize(raw, "R@1_tol")
        st.to_csv(out_dir / "summary_tol.csv", index=False)
        for (ye, k), g in st.groupby(["y_enc", "k"]):
            plotting.anchor_curves(g, figs / f"anchor_curves_tol__{ye}__k{k}", fams, series="x_enc",
                                   title=f"Rotation bridge to {ye}, ±{tol_s} s tolerance (k = {k})",
                                   metric_label=f"Recall@1 within ±{tol_s} s")
        m_max = int(st.m.max())
        piv = st[st.m == m_max].pivot_table(index=["x_enc", "y_enc", "k"], columns="method", values="mean")
        meths = [m for m in ["procrustes", "ridge", "cca", "identity", "random_rot"] if m in piv.columns]
        lines += ["", f"## Recall@1 within ±{tol_s} s of the true moment (m = {m_max})", "",
                  "A hit is any frame of the same recording within the tolerance: neighbouring "
                  "frames are near-duplicates, so exact-frame recall mostly measures noise.", "",
                  "| x encoder | y encoder | k | " + " | ".join(plotting.METHOD_LABEL[m] for m in meths) + " |",
                  "|---|---|---|" + "---|" * len(meths)]
        for (xe, ye, k), r in piv.iterrows():
            lines.append(f"| {xe} | {ye} | {k} | " + " | ".join(
                "–" if np.isnan(r[m]) else f"{r[m]:.3f}" for m in meths) + " |")

    # Table 2: transfer.
    if "tr_cross" in raw.columns:
        rows = []
        for (xe, ye, k, meth, m), g in raw.dropna(subset=["tr_cross"]).groupby(
                ["x_enc", "y_enc", "k", "method", "m"]):
            mu, lo, hi = mean_ci(g.tr_cross)
            rows.append({"x_enc": xe, "y_enc": ye, "k": k, "method": meth, "m": m, "cross": mu,
                         "cross_lo": lo, "cross_hi": hi, "within": g.tr_within.mean(),
                         "chance": g.tr_chance.mean()})
        tr = pd.DataFrame(rows)
        tr.to_csv(out_dir / "transfer.csv", index=False)
        lines += ["", "## Zero-shot cross-modal transfer (Table 2)", "",
                  "Classifier trained on y-side embeddings, applied to bridged x-side test items.", "",
                  "| x | y | k | method | m | cross acc [95 % CI] | within acc | chance |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in tr[tr.m == tr.m.max()].iterrows():
            lines.append(f"| {r.x_enc} | {r.y_enc} | {r.k} | {r.method} | {r.m} | {r.cross:.3f} "
                         f"[{r.cross_lo:.3f}, {r.cross_hi:.3f}] | {r.within:.3f} | {r.chance:.3f} |")

    lines += ["", "## Go / no-go reading", "", go_no_go(summ, 1 / n_test), ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"tables, figures and report.md written to {out_dir}")


def go_no_go(summ: pd.DataFrame, chance: float, min_x_chance: float = 10.0) -> str:
    """Week-0 gate: do rotation curves separate between x encoders at small-to-moderate m?

    At the smallest k and m in {50, 100, 250}: the best and worst x encoder must have
    non-overlapping 95 % CIs *and* the best must be at least ``min_x_chance`` times chance.
    (Without the second condition two near-chance curves can "separate" on noise.)
    """
    s = summ[(summ.method == "procrustes") & (summ.k == summ.k.min())]
    out, hits = [], 0
    for ye, g in s.groupby("y_enc"):
        if g.x_enc.nunique() < 2:
            continue
        for m in [m for m in sorted(g.m.unique()) if m in (50, 100, 250)]:
            gm = g[g.m == m].sort_values("mean")
            lo_enc, hi_enc = gm.iloc[0], gm.iloc[-1]
            sep = hi_enc.lo > lo_enc.hi
            big = hi_enc["mean"] >= min_x_chance * chance
            hits += sep and big
            order = " > ".join(gm.x_enc.iloc[::-1])
            out.append(f"- y = {ye}, m = {m}: {order} | best {hi_enc['mean']:.3f} "
                       f"({hi_enc['mean'] / chance:.0f}x chance), worst {lo_enc['mean']:.3f} → "
                       + ("separated" if sep and big else
                          "CIs overlap" if not sep else f"separated but below {min_x_chance:.0f}x chance"))
    if not out:
        return "Need at least two x encoders and m in {50, 100, 250} to judge separation."
    verdict = ("GO: rotation curves separate by encoder well above chance."
               if hits else
               "NO CLEAR SEPARATION: consider the scenario C/D framing (plan §9) before scaling up.")
    return "\n".join(out + ["", f"**{verdict}**"])


if __name__ == "__main__":
    build_all(Path(sys.argv[1]))
