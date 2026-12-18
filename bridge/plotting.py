"""Paper figures (static matplotlib, PNG + PDF).

Colour follows the entity, never its rank: each encoder *objective family* and each
bridge method has a fixed colour, so the same family looks the same in every figure.
Palette = the validated default categorical order (light mode). Low-contrast slots
(orange, aqua, yellow, magenta) are always direct-labelled.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"

FAMILY_COLOR = {
    "jepa": SLOTS[0], "contrastive": SLOTS[1], "self-distillation": SLOTS[2],
    "reconstruction": SLOTS[3], "next-token": SLOTS[4], "sentence": SLOTS[5],
    "supervised": SLOTS[6], "other": SLOTS[7],
}
METHOD_COLOR = {"procrustes": SLOTS[0], "ridge": SLOTS[1], "cca": SLOTS[2],
                "random_rot": NEUTRAL, "shuffled": "#c4c4c4", "identity": SLOTS[6]}
METHOD_LABEL = {"procrustes": "Rotation (Procrustes)", "ridge": "Linear map (ridge)", "cca": "CCA",
                "random_rot": "Random rotation", "shuffled": "Shuffled anchors", "identity": "Identity"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=8, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _save(fig, out: str | Path):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _color_for(enc: str, families: dict, used: dict) -> str:
    fam = families.get(enc, families.get(enc.split("__")[0], "other"))  # enc__L20 -> enc
    if fam in FAMILY_COLOR and FAMILY_COLOR[fam] not in used.values():
        used[enc] = FAMILY_COLOR[fam]
    else:  # two encoders of one family: next free slot, in fixed order
        used[enc] = next(c for c in SLOTS if c not in used.values())
    return used[enc]


def _end_labels(ax, ends):
    """Direct labels at line ends, spread apart so none collide or leave the axes."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06
    ends = sorted(ends)
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):  # push up to keep the minimum gap
        ys[i] = max(ys[i], ys[i - 1] + gap)
    over = ys[-1] - hi
    if over > 0:  # then slide the stack back inside, keeping gaps
        ys[-1] = hi
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    for (_, enc, x), y in zip(ends, ys):  # x * 1.12 = a small gap on the log axis
        ax.text(x * 1.12, y, enc, va="center", fontsize=7, color=TEXT, clip_on=False)


def anchor_curves(summary: pd.DataFrame, out, families: dict | None = None, series="x_enc",
                  method="procrustes", k=None, chance: float | None = None, title: str = "",
                  metric_label: str = "Recall@1 (mean of both directions)"):
    """Fig. 2: score vs anchors (log x), one line per encoder, 95 % CI band."""
    families = families or {}
    s = summary[summary.method == method]
    if k is not None:
        s = s[s.k == k]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    used: dict = {}
    ends = []
    for enc, g in sorted(s.groupby(series), key=lambda kv: kv[0]):
        g = g.sort_values("m")
        c = _color_for(enc, families, used)
        ax.fill_between(g.m, g.lo, g.hi, color=c, alpha=0.15, linewidth=0)
        ax.plot(g.m, g["mean"], color=c, lw=1.6, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=0.8, label=enc)
        ends.append((float(g["mean"].iloc[-1]), enc, float(g.m.iloc[-1])))
    if chance is not None:
        ax.axhline(chance, color=NEUTRAL, lw=1, ls=":", zorder=0)
        ax.text(s.m.max(), chance, "chance ", ha="right", va="bottom", fontsize=7, color=TEXT2)
    _end_labels(ax, ends)
    ax.set_xscale("log")
    ax.set_xlabel("Paired anchors m (log scale)", fontsize=9)
    ax.set_ylabel(metric_label, fontsize=9)
    if title:
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _save(fig, out)


def method_comparison(summary: pd.DataFrame, out, m: int, k=None, pair_col="pair",
                      methods=("procrustes", "ridge", "cca", "random_rot", "shuffled"), title=""):
    """Fig. 3: rotation vs linear map vs controls at a fixed anchor count. Dot + CI per
    method, one row per encoder pair / modality pair."""
    s = summary[(summary.m == m) & summary.method.isin(methods)]
    if k is not None:
        s = s[s.k == k]
    pairs = sorted(s[pair_col].unique())
    fig, ax = plt.subplots(figsize=(5.6, 0.45 * len(pairs) + 1.2))
    offs = np.linspace(-0.25, 0.25, len(methods))
    for off, meth in zip(offs, methods):
        g = s[s.method == meth].set_index(pair_col).reindex(pairs)
        ys = np.arange(len(pairs)) + off
        ax.errorbar(g["mean"], ys, xerr=[g["mean"] - g.lo, g.hi - g["mean"]], fmt="o", ms=4.5,
                    color=METHOD_COLOR[meth], ecolor=METHOD_COLOR[meth], elinewidth=1.2,
                    capsize=0, markeredgecolor="white", markeredgewidth=0.6,
                    label=METHOD_LABEL[meth])
    ax.set_yticks(range(len(pairs)), pairs, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"Recall@1 at m = {m} anchors", fontsize=9)
    if title:
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, out)


def gap_vs_error(df: pd.DataFrame, out, x="gap", y="error", label_col=None, rho=None, title="",
                 xlabel="Measured spectral gap", ylabel="Alignment error (1 − Recall@1)"):
    """Fig. 4 (optional): measured spectral gap vs post-rotation alignment error.
    Bootstrap CIs (gap_lo / gap_hi) are drawn when the x column is the measured gap."""
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    if x == "gap" and {"gap_lo", "gap_hi"} <= set(df.columns):
        # Subsample-bootstrap intervals need not contain the full-sample gap; clip at 0.
        xerr = [(df[x] - df.gap_lo).clip(lower=0), (df.gap_hi - df[x]).clip(lower=0)]
        ax.errorbar(df[x], df[y], xerr=xerr, fmt="none",
                    ecolor=SLOTS[0], alpha=0.5, elinewidth=1)
    ax.scatter(df[x], df[y], s=36, color=SLOTS[0], edgecolor="white", linewidth=1.5, zorder=3)
    if label_col:
        for _, r in df.iterrows():
            ax.annotate(str(r[label_col]), (r[x], r[y]), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.5, color=TEXT2)
    if rho is not None:
        ax.text(0.98, 0.95, f"Spearman ρ = {rho['rho']:.2f}  (p = {rho['p']:.3g}, n = {rho['n']})",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=TEXT)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if title:
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    _style(ax)
    _save(fig, out)
