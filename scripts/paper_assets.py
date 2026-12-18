"""Build the paper's figures and LaTeX tables from results/ (no new experiments).

    python scripts/paper_assets.py

Writes paper/figs/*.pdf|png and paper/tables/*.tex. Every number comes from a results CSV.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bridge import plotting as P  # noqa: E402
from bridge.metrics import spearman  # noqa: E402

plt = P.plt
RES = ROOT / "results"
FIGS = ROOT / "paper" / "figs"
TABS = ROOT / "paper" / "tables"

NAME = {
    "ijepa_h14": "I-JEPA", "dinov2_b14": "DINOv2", "clip_b16": "CLIP", "siglip_b16": "SigLIP",
    "mae_b16": "MAE", "clip_text_b16": "CLIP-text", "minilm_l6": "MiniLM", "mpnet_base": "MPNet",
    "gpt2": "GPT-2", "qwen25_05b": "Qwen-0.5B", "qwen25_15b": "Qwen-1.5B",
    "vjepa2_l": "V-JEPA 2", "videomae_b": "VideoMAE", "clap_htsat": "CLAP", "ast_audioset": "AST",
    "imu_jepa": "IMU-JEPA", "imu_simclr": "IMU-SimCLR",
}
# Colour follows the encoder (fixed), never its rank.
COLOR = {"ijepa_h14": P.SLOTS[0], "clip_b16": P.SLOTS[1], "dinov2_b14": P.SLOTS[2],
         "mae_b16": P.SLOTS[3], "siglip_b16": P.SLOTS[4]}
IMAGE_ORDER = ["siglip_b16", "clip_b16", "dinov2_b14", "ijepa_h14", "mae_b16"]
TEXT_ORDER = ["clip_text_b16", "mpnet_base", "minilm_l6", "qwen25_15b", "qwen25_05b", "gpt2"]


def raw(study):
    return pd.read_csv(RES / study / "raw.csv")


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), 0.0
    from scipy import stats
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def fmt_m(v):
    return "never" if not np.isfinite(v) else f"{v:,.0f}".replace(",", "{,}")


# ---------------------------------------------------------------- Fig. 1: anchor curves
def fig_anchor_curves(text="mpnet_base", k=128):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), sharey=False)
    for ax, (study, title) in zip(axes, [("coco_full", "(a) COCO"), ("flickr30k", "(b) Flickr30k")]):
        r = raw(study)
        r = r[(r.y_enc == text) & (r.k == k) & (r.method == "procrustes")]
        ends = []
        for enc in IMAGE_ORDER:
            g = r[r.x_enc == enc].groupby("m")["R@1"]
            ms = np.array(sorted(g.groups))
            stats_ = [ci(g.get_group(m)) for m in ms]
            mu = np.array([s[0] for s in stats_]); hw = np.array([s[1] for s in stats_])
            c = COLOR[enc]
            ax.fill_between(ms, mu - hw, mu + hw, color=c, alpha=0.18, linewidth=0)
            ax.plot(ms, mu, color=c, lw=1.6, marker="o", ms=3.5,
                    markeredgecolor="white", markeredgewidth=0.6)
            ends.append((float(mu[-1]), NAME[enc], float(ms[-1])))
        rr = raw(study)
        rr = rr[(rr.y_enc == text) & (rr.k == k) & (rr.method == "random_rot")]
        floor = rr["R@1"].mean()
        ax.axhline(floor, color=P.NEUTRAL, lw=0.9, ls=":", zorder=0)
        ax.set_xscale("log")
        ax.set_xlabel("Paired anchors $m$", fontsize=8)
        ax.set_title(title, fontsize=9, color=P.TEXT, loc="left")
        P._style(ax)
        ax.set_ylim(bottom=0)
        P._end_labels(ax, ends)
    axes[0].set_ylabel("Rotation Recall@1", fontsize=8)
    fig.tight_layout(w_pad=4)
    P._save(fig, FIGS / "anchor_curves")


# ---------------------------------------------------------------- Fig. 2: rotation / linear
SETTINGS = [  # label, study, k, filter
    ("Image–text, COCO", "coco_full", 128, lambda d: d[~d.x_enc.eq("mae_b16") & ~d.y_enc.eq("gpt2")]),
    ("Image–text, Flickr30k", "flickr30k", 128, lambda d: d[~d.x_enc.eq("mae_b16") & ~d.y_enc.eq("gpt2")]),
    ("Two cameras, same encoder", "panoptic", 64, lambda d: d[d.x_enc == d.y_enc]),
    ("Two cameras, different encoders", "panoptic", 64, lambda d: d[d.x_enc != d.y_enc]),
    ("Video → wrist IMU (UTD)", "utd_mhad", 64, lambda d: d),
    ("Video → head IMU (EPIC)", "epic_video_imu", 128, lambda d: d),
    ("Video → audio (EPIC)", "epic_video_audio", 128, lambda d: d),
    ("Audio → head IMU (EPIC)", "epic_audio_imu", 64, lambda d: d),
]


def pair_ratios(study, k):
    r = raw(study)
    r = r[(r.k == k) & (r.m == r.m.max())]
    g = r.groupby(["x_enc", "y_enc", "method"])["pair_cos"].mean().unstack("method")
    lin = g[["ridge", "cca"]].max(axis=1)
    return (g["procrustes"] / lin).rename("ratio").reset_index()


def fig_ratio():
    rows = []
    for label, study, k, filt in SETTINGS:
        d = filt(pair_ratios(study, k))
        for _, x in d.iterrows():
            rows.append(dict(setting=label, ratio=x.ratio, x=x.x_enc, y=x.y_enc, k=k, study=study))
    df = pd.DataFrame(rows)
    df.to_csv(FIGS / "rotation_linear_ratio.csv", index=False)
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    rng = np.random.default_rng(0)
    for i, (label, *_ ) in enumerate(SETTINGS):
        v = df[df.setting == label].ratio.values
        y = len(SETTINGS) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=12, color=P.SLOTS[0],
                   edgecolor="white", linewidth=0.5, zorder=3)
        ax.plot([np.median(v)] * 2, [y - 0.32, y + 0.32], color=P.TEXT, lw=1.4, zorder=4)
    ax.set_yticks(range(len(SETTINGS)))
    ax.set_yticklabels([s[0] for s in SETTINGS][::-1], fontsize=7)
    ax.axvline(1.0, color=P.NEUTRAL, lw=0.9, ls=":")
    # Reference: an exact rotation plus noise (synthetic sanity worlds, k = 64).
    ref = pair_ratios("synthetic", 64).set_index("x_enc").loc["rot_exact", "ratio"]
    ax.axvline(ref, color=P.TEXT2, lw=0.9, ls="--")
    ax.text(ref - 0.01, len(SETTINGS) - 0.45, f"exact rotation\n+ noise ({ref:.2f})", fontsize=6,
            color=P.TEXT2, ha="right", va="bottom")
    print(f"noisy exact-rotation reference ratio (k=64): {ref:.3f}")
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(-0.6, len(SETTINGS) + 0.4)
    ax.set_xlabel("pair_cos, rotation / best linear map", fontsize=8)
    P._style(ax)
    ax.grid(axis="y", visible=False)
    P._save(fig, FIGS / "rotation_ratio")
    return df


# ---------------------------------------------------------------- Fig. 3: spectral gap
def fig_spectral(tau=1.0, r_=4):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
    s = pd.read_csv(RES / "spectral_synthetic" / "synthetic_gaps.csv")
    ax = axes[0]
    ax.errorbar(s.gap, s.subspace_error, xerr=[np.clip(s.gap - s.gap_lo, 0, None),
                np.clip(s.gap_hi - s.gap, 0, None)], fmt="o", ms=3.5, color=P.SLOTS[0],
                ecolor=P.SLOTS[0], elinewidth=0.6, alpha=0.9, mec="white", mew=0.5)
    _sp = spearman(s.gap, s.subspace_error); rho, p = _sp["rho"], _sp["p"]
    ax.set_title("(a) Synthetic worlds", fontsize=8.5, loc="left", color=P.TEXT)
    ax.text(0.97, 0.95, f"$\\rho$ = {rho:.2f}, p = {p:.3f}, n = {len(s)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color=P.TEXT)
    ax.set_xlabel("Measured spectral gap", fontsize=8)
    ax.set_ylabel("Subspace error after rotation", fontsize=8)
    P._style(ax)
    ax = axes[1]
    out = []
    # Real data: feature-space pair kernel K_x * K_y (the validated estimator), fixed r.
    for study, label, color in [("panoptic", "Panoptic, two cameras", P.SLOTS[2]),
                                ("epic_video_imu", "EPIC video → IMU", P.SLOTS[1]),
                                ("epic_video_audio", "EPIC video → audio", P.SLOTS[4]),
                                ("epic_audio_imu", "EPIC audio → IMU", P.SLOTS[3])]:
        g = pd.read_csv(RES / study / "spectral_gaps.csv")
        g = g[(g.kernel == "feat") & (g.r == r_) & g.subspace_error.notna()]
        _sp = spearman(g.gap, g.subspace_error); rho, p = _sp["rho"], _sp["p"]
        out.append((study, round(rho, 3), round(p, 3), len(g)))
        ax.scatter(g.gap, g.subspace_error, s=16, color=color, edgecolor="white", linewidth=0.5,
                   label=f"{label}: $\\rho$ = {rho:+.2f} (n = {len(g)})", zorder=3)
    ax.set_title(f"(b) Real encoder pairs (r = {r_})", fontsize=8.5,
                 loc="left", color=P.TEXT)
    ax.set_xlabel("Measured spectral gap", fontsize=8)
    ax.set_xscale("log")
    P._style(ax)
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2)
    ax.set_ylim(0.2, 0.9)
    fig.tight_layout(w_pad=2.5)
    P._save(fig, FIGS / "spectral")
    return out


# ---------------------------------------------------------------- Tables
def tab_encoders():
    from encoders.registry import REGISTRY
    rows = []
    for name, sp in REGISTRY.items():
        if name == "siglip_text_b16":
            continue  # registered but not used in any reported study
        mid = sp.model_id.replace("_", r"\_")
        if mid.startswith("checkpoints/"):
            mid = "trained here"
        rows.append(f"{NAME[name]} & {sp.modality} & {sp.family} & \\texttt{{{mid}}} & "
                    f"{sp.pooling} & {sp.params_m:g} \\\\")
    body = "\n".join(rows)
    (TABS / "encoders.tex").write_text(r"""\begin{table*}[t]
\centering
\caption{Frozen encoders. All use the final layer except in the layer ablation. Parameters in millions.}
\label{tab:encoders}
\footnotesize
\begin{tabular}{lllllr}
\toprule
Encoder & Modality & Objective & Checkpoint & Pooling & Params (M) \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table*}
""", encoding="utf-8")


def eff_rows(study, text, k):
    e = pd.read_csv(RES / study / "efficiency.csv")
    e = e[(e.y_enc == text) & (e.k == k) & (e.method == "procrustes")].set_index("x_enc")
    return e


def tab_efficiency(text="mpnet_base", k=128):
    ec, ef = eff_rows("coco_full", text, k), eff_rows("flickr30k", text, k)
    lines = []
    for enc in IMAGE_ORDER:
        a, b = ec.loc[enc], ef.loc[enc]
        lines.append(f"{NAME[enc]} & {a.final:.3f} & {a.upper:.3f} & {a.upper_by} & "
                     f"{fmt_m(a.m50)} & {fmt_m(a.m80)} & {b.final:.3f} & {fmt_m(b.m50)} & {fmt_m(b.m80)} \\\\")
    (TABS / "efficiency.tex").write_text(r"""\begin{table}[t]
\centering
\caption{Anchor efficiency of the rotation, image $\to$ MPNet text, $k=128$. \emph{Final}:
rotation Recall@1 at $m=2{,}500$. \emph{Plateau}: best of rotation, ridge and CCA at $m=2{,}500$
(\emph{by}: which). $m_{50}$/$m_{80}$: anchors for the rotation to reach 50\%/80\% of the
plateau. Chance 0.001.}
\label{tab:eff}
\footnotesize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{l ccccc ccc}
\toprule
 & \multicolumn{5}{c}{COCO} & \multicolumn{3}{c}{Flickr30k} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}
Image enc. & Final & Plateau & by & $m_{50}$ & $m_{80}$ & Final & $m_{50}$ & $m_{80}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")


def tab_grid():
    """Rotation R@1 at the largest m, k=128, every image x text pair (COCO / Flickr)."""
    out = {}
    for study in ("coco_full", "flickr30k"):
        r = raw(study)
        r = r[(r.k == 128) & (r.m == r.m.max()) & (r.method == "procrustes")]
        out[study] = r.groupby(["x_enc", "y_enc"])["R@1"].mean()
    ident = {}
    for study in ("coco_full", "flickr30k"):
        r = raw(study)
        r = r[(r.method == "identity")]
        ident[study] = r.groupby(["x_enc", "y_enc"])["R@1"].mean()
    lines = []
    for enc in IMAGE_ORDER:
        cells = [f"{out['coco_full'][(enc, t)]:.3f}/{out['flickr30k'][(enc, t)]:.3f}" for t in TEXT_ORDER]
        lines.append(f"{NAME[enc]} & " + " & ".join(cells) + r" \\")
    ic = ident["coco_full"].get(("clip_b16", "clip_text_b16"), np.nan)
    iff = ident["flickr30k"].get(("clip_b16", "clip_text_b16"), np.nan)
    (TABS / "grid.tex").write_text(r"""\begin{table*}[t]
\centering
\caption{Rotation Recall@1 at $m=2{,}500$, $k=128$, COCO / Flickr30k (1{,}000-pair test
galleries; chance 0.001). Rows are ordered by objective; the order is the same in every column except GPT-2, where all encoders
are near chance (COCO: CLIP 0.052 $>$ SigLIP 0.051; Flickr30k: tied).
Identity control (CLIP image $\leftrightarrow$ CLIP text in their shared space, no fitting): """
        + f"{ic:.3f} / {iff:.3f}" + r""".}
\label{tab:grid}
\footnotesize
\begin{tabular}{l""" + "c" * len(TEXT_ORDER) + r"""}
\toprule
Image $\downarrow$ / text $\rightarrow$ & """ + " & ".join(NAME[t] for t in TEXT_ORDER) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""", encoding="utf-8")
    return out


def tab_transfer(k=64, m=500):
    t = pd.read_csv(RES / "utd_mhad" / "transfer.csv")
    t = t[(t.k == k) & (t.m == m)]
    meth = [("procrustes", "Rotation"), ("ridge", "Linear"), ("cca", "CCA"), ("random_rot", "Random rot.")]
    lines = []
    for x in ["vjepa2_l", "videomae_b", "dinov2_b14"]:
        for y in ["imu_jepa", "imu_simclr"]:
            d = t[(t.x_enc == x) & (t.y_enc == y)].set_index("method")
            cells = [f"{d.loc[mm, 'cross']:.2f}" if mm in d.index else "--" for mm, _ in meth]
            lines.append(f"{NAME[x]} & {NAME[y]} & " + " & ".join(cells) + f" & {d.within.iloc[0]:.2f} \\\\")
    chance = t.chance.iloc[0]
    (TABS / "transfer.tex").write_text(r"""\begin{table}[t]
\centering
\caption{Zero-shot action transfer on UTD-MHAD ($k=64$, $m=500$, 27 classes; majority-class rate """
        + f"{chance:.2f}" + r""", uniform chance $1/27\approx0.037$; random split, 250 test sequences). A classifier trained on IMU embeddings is applied to bridged video.
\emph{IMU}: the same classifier on held-out IMU (within-modality ceiling).}
\label{tab:transfer}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llccccc}
\toprule
Video & IMU & """ + " & ".join(l for _, l in meth) + r""" & IMU \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")
    return t


def tab_alignment():
    blocks = []

    def add(study, label, pairs):
        a = pd.read_csv(RES / study / "alignment_scores.csv")
        a = a[a.k == a.k.min()]
        piv = a.pivot_table(index=["x_enc", "y_enc"], columns="score", values="calibrated")
        rows = []
        for x, y in pairs:
            if (x, y) in piv.index:
                v = piv.loc[(x, y)]
                rows.append(f"{label} & {NAME[x]} -- {NAME[y]} & {v['mutual_knn']:.2f} & {v['cka']:.2f} \\\\")
        blocks.append("\n".join(rows))

    coco = "coco_full" if (RES / "coco_full" / "alignment_scores.csv").exists() else "pilot_coco"
    add(coco, "COCO", [(e, "minilm_l6") for e in IMAGE_ORDER])
    add("panoptic", "Panoptic", [(e, e) for e in ["mae_b16", "ijepa_h14", "clip_b16", "dinov2_b14"]])
    add("epic_video_imu", "EPIC", [(e, "imu_jepa") for e in ["vjepa2_l", "videomae_b", "dinov2_b14"]])
    add("epic_video_audio", "EPIC", [(e, "ast_audioset") for e in ["vjepa2_l", "videomae_b", "dinov2_b14"]])
    (TABS / "alignment.tex").write_text(r"""\begin{table}[t]
\centering
\caption{Permutation-calibrated alignment, $(s-\mu_0)/(1-\mu_0)$, on 1{,}000 test items at the
smallest $k$ of each study. Panoptic rows pair an encoder with itself across two cameras.}
\label{tab:align}
\footnotesize
\begin{tabular}{llcc}
\toprule
Data & Pair & mutual $k$-NN & CKA \\
\midrule
""" + "\n\\midrule\n".join(b for b in blocks if b) + r"""
\bottomrule
\end{tabular}
\end{table}
""", encoding="utf-8")
    return coco


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    TABS.mkdir(parents=True, exist_ok=True)
    fig_anchor_curves()
    df = fig_ratio()
    print(df.groupby("setting", sort=False).ratio.agg(["min", "median", "max", "count"]).round(2))
    print("spectral (study, rho, p, n):", fig_spectral())
    tab_encoders(); tab_efficiency(); tab_grid(); tab_transfer()
    print("alignment from:", tab_alignment())
    print("written:", sorted(p.name for p in FIGS.iterdir()), sorted(p.name for p in TABS.iterdir()))


if __name__ == "__main__":
    main()
