"""Figures shared by the studies, written for readers who are not machine-learning people.

Three charts per study, plus one overview:

- ``gap_chart``: for each feature set, the score in a part of Italy the model never saw
  (filled dot) next to the usual random-split score (hollow dot). The line between them is
  how much a random split flatters the model.
- ``label_curve``: how the score grows with the number of labelled examples, on new areas.
- ``by_area``: the score in each held-out area, so a weak region is visible.
- ``overview``: the gap charts of several studies side by side, for the top of the README.

Colours follow the feature set, never its rank: a model keeps its colour in every chart.
The categorical palette was checked for colour-blind separation; every series is also
labelled by name on the chart, so colour is never the only cue. Baselines (location only,
plain Sentinel-2 bands) are grey.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Validated categorical order (light surface): blue, orange, aqua, violet. Fixed, never cycled.
PALETTE = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17", "#f2a600", "#ec4647"]
BASELINE = "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BASELINES = ("Location only", "Sentinel-2")

# Display names: the data keeps its technical names; charts use plain ones.
LABELS = {
    "Location only": "Location only (no satellite data)",
    "AlphaEarth 2018 + location": "AlphaEarth 2018 + location",
}


def label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    if name.startswith("AlphaEarth change "):
        b, a = name.split()[-1].split("-")
        return f"AlphaEarth, change {a} to {b}"
    return name


def colours(names) -> dict:
    """Fixed colour per feature set: baselines grey, the rest in palette order by name."""
    names = sorted(set(names))
    out, i = {}, 0
    for n in names:
        if n.startswith(BASELINES):
            out[n] = BASELINE
        else:
            out[n] = PALETTE[i % len(PALETTE)]
            i += 1
    return out


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 1, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "legend.frameon": False,
    })
    return plt


def _wrap(text, fig, fontsize):
    import textwrap
    chars = int(fig.get_figwidth() * 72 * 0.96 / (fontsize * 0.56))
    return "\n".join(textwrap.wrap(text, chars))


def _titles(fig, title, subtitle=None, note=None):
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / h, title, fontsize=13.5, fontweight="bold", va="top", color=INK)
    if subtitle:
        fig.text(0.02, 1 - 0.52 / h, _wrap(subtitle, fig, 9.5), fontsize=9.5, va="top", color=INK2, linespacing=1.4)
    if note:
        fig.text(0.02, 0.1 / h, _wrap(note, fig, 7.5), fontsize=7.5, va="bottom", color=INK2, linespacing=1.4)


def _best(res, metric):
    """Best head per feature set: highest mean score on new areas with all labels."""
    full = res[(res["split"] == "spatial") & (res["budget"] == "all")]
    m = full.groupby(["features", "head"])[metric].mean().reset_index()
    return m.loc[m.groupby("features")[metric].idxmax()].set_index("features")["head"]


def _gap_table(res, metric):
    best = _best(res, metric)
    full = res[res["budget"] == "all"]
    rows = []
    for fs, h in best.items():
        g = full[(full["features"] == fs) & (full["head"] == h)]
        rows.append((fs, g[g["split"] == "spatial"][metric].mean(), g[g["split"] == "random"][metric].mean()))
    return pd.DataFrame(rows, columns=["features", "new", "random"]).sort_values("new")


def _gap_axes(ax, res, metric, xlabel, xlim=None, col=None):
    t = _gap_table(res, metric)
    col = col or colours(t["features"])
    y = np.arange(len(t))
    lo_all, hi_all = (xlim if xlim else (min(t["new"].min(), t["random"].min()), max(t["new"].max(), t["random"].max())))
    span = max(hi_all - lo_all, 1e-9)
    for yi, r in zip(y, t.itertuples()):
        c = col[r.features]
        ax.plot([r.new, r.random], [yi, yi], color=c, lw=2, alpha=0.35, solid_capstyle="round", zorder=1)
        ax.scatter(r.random, yi, s=70, facecolor="white", edgecolor=c, linewidth=2, zorder=3)
        ax.scatter(r.new, yi, s=90, color=c, edgecolor="white", linewidth=2, zorder=4)
        ax.text(r.new, yi + 0.28, f"{r.new:.2f}", ha="center", fontsize=8.5, color=INK, fontweight="bold")
        if abs(r.random - r.new) >= 0.09 * span:
            ax.text(r.random, yi + 0.28, f"{r.random:.2f}", ha="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [label(f) for f in t["features"]], fontsize=9.5, color=INK)
    ax.set_ylim(-0.6, len(t) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    if ax.get_xlim()[0] < 0 < ax.get_xlim()[1]:
        ax.axvline(0, color=INK2, lw=1, zorder=0)
    return t


def _gap_key(fig, x=0.02, y=0.83):
    w = fig.get_figwidth()
    fig.text(x, y, "●", color=INK, fontsize=11, va="center")
    fig.text(x + 0.2 / w, y, "tested in a part of Italy the model never saw", fontsize=8.5, color=INK2, va="center")
    fig.text(x + 3.5 / w, y, "○", color=INK, fontsize=12, va="center")
    fig.text(x + 3.7 / w, y, "usual random test (flatters the model)", fontsize=8.5, color=INK2, va="center")


def gap_chart(res: pd.DataFrame, metric: str, path, title: str, xlabel=None, subtitle=None, note=None):
    plt = _plt()
    n = res["features"].nunique()
    fig, ax = plt.subplots(figsize=(8, 2.6 + 0.55 * n))
    _gap_axes(ax, res, metric, xlabel or metric)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.33, right=0.97, top=1 - 1.45 / h, bottom=0.95 / h)
    _titles(fig, title, subtitle, note)
    _gap_key(fig, y=1 - 1.2 / h)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def overview(panels, path, title, subtitle=None, note=None):
    """panels: list of (res, metric, panel title, x label, xlim)."""
    plt = _plt()
    n = max(p[0]["features"].nunique() for p in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 2.6 + 0.55 * n))
    axes = np.atleast_1d(axes)
    for ax, (res, metric, ptitle, xlabel, xlim) in zip(axes, panels):
        _gap_axes(ax, res, metric, xlabel, xlim)
        ax.set_title(ptitle, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.19, right=0.98, top=1 - 1.75 / h, bottom=0.85 / h, wspace=0.85)
    _titles(fig, title, subtitle, note)
    _gap_key(fig, y=1 - 1.05 / h)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def label_curve(res: pd.DataFrame, metric: str, path, title: str, head: str | None = None, ylabel=None,
                subtitle=None, note=None):
    """Score on new areas vs number of labelled examples; best head per feature set, ±1 SD band."""
    plt = _plt()
    r = res[res["split"] == "spatial"]
    best = _best(res, metric) if head is None else None
    if best is not None:
        r = r[[best.get(f) == h for f, h in zip(r["features"], r["head"])]]
    else:
        r = r[r["head"] == head]
    col = colours(r["features"].unique())
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ends = []
    for fs, g in r.groupby("features"):
        s = g.groupby("budget").agg(n=("n_train", "mean"), m=(metric, "mean"), sd=(metric, "std")).sort_values("n")
        c = col[fs]
        ax.fill_between(s["n"], s["m"] - s["sd"], s["m"] + s["sd"], color=c, alpha=0.10, lw=0)
        ax.plot(s["n"], s["m"], "-", color=c, lw=2, zorder=3)
        ax.scatter(s["n"], s["m"], s=55, color=c, edgecolor="white", linewidth=2, zorder=4)
        ends.append([s["m"].iloc[-1], s["n"].iloc[-1], fs, c])
    # direct labels at the right end, nudged apart so they never overlap
    ends.sort(key=lambda e: e[0])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.075
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (yv, xv, fs, c), yl in zip(ends, ys):
        ax.annotate(f"{yv:.2f}  {label(fs)}", (xv, yv), xytext=(xv * 1.15, yl), fontsize=8.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=c, lw=1, shrinkA=0, shrinkB=4), annotation_clip=False)
    ax.set_xscale("log")
    ns = sorted(r.groupby("budget")["n_train"].mean().items(), key=lambda kv: kv[1])
    ax.set_xticks([v for _, v in ns], [f"all\n(~{v:,.0f})" if k == "all" else f"{int(k):,}" for k, v in ns])
    ax.minorticks_off()
    ax.set_xlim(ns[0][1] * 0.8, ns[-1][1] * 1.06)
    ax.spines["bottom"].set_visible(True)
    ax.set_xlabel("labelled examples used for training")
    ax.set_ylabel(ylabel or metric)
    ax.grid(axis="x", visible=False)
    for sp in ("right",):
        ax.spines[sp].set_visible(False)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.09, right=0.66, top=1 - 1.15 / h, bottom=1.25 / h)
    _titles(fig, title, subtitle, note)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def by_area(res: pd.DataFrame, metric: str, path, title: str, ylabel=None, subtitle=None, note=None,
            area_names: dict | None = None):
    """Score in each held-out area (best head per feature set, all labels)."""
    plt = _plt()
    best = _best(res, metric)
    r = res[(res["split"] == "spatial") & (res["budget"] == "all")]
    r = r[[best.get(f) == h for f, h in zip(r["features"], r["head"])]]
    t = r.groupby(["fold", "features"])[metric].mean().unstack()
    order = list(best.index[np.argsort([-r[r["features"] == f][metric].mean() for f in best.index])])
    t = t[order]
    col = colours(t.columns)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    k = len(t.columns)
    w = 0.78 / k
    x = np.arange(len(t.index))
    for i, fs in enumerate(t.columns):
        ax.bar(x + i * w - 0.39 + w / 2, t[fs], w * 0.9, color=col[fs], label=label(fs), edgecolor="white", linewidth=0)
    ax.axhline(0, color=INK2, lw=1)
    names = area_names or {}
    ax.set_xticks(x, [names.get(a, a) for a in t.index], color=INK)
    ax.set_ylabel(ylabel or metric)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=k if k <= 4 else 3, fontsize=8.5, handlelength=1, columnspacing=1.4)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.1, right=0.97, top=1 - 1.45 / h, bottom=0.85 / h)
    _titles(fig, title, subtitle, note)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def markdown_table(res: pd.DataFrame, metric: str, digits: int = 2, label: str | None = None) -> str:
    """Best head per feature set: spatial hold-out vs random split at full budget, plus a small budget."""
    full = res[res["budget"] == "all"]
    rows = []
    for fs, g in full.groupby("features"):
        sp = g[g["split"] == "spatial"].groupby("head")[metric].mean()
        h = sp.idxmax()
        rnd = g[(g["split"] == "random") & (g["head"] == h)][metric].mean()
        small = res[(res["features"] == fs) & (res["split"] == "spatial") & (res["head"] == h)]
        budgets = sorted([b for b in small["budget"].unique() if b != "all"], key=int)
        low = small[small["budget"] == budgets[0]][metric].mean() if budgets else np.nan
        rows.append((fs, h, sp.max(), rnd, budgets[0] if budgets else "", low))
    rows.sort(key=lambda r: -r[2])
    lab = label or metric
    out = [f"| Features | Best head | {lab}, new area | {lab}, random split | {lab}, new area, {rows[0][4]} labels |",
           "|---|---|---|---|---|"]
    for fs, h, a, b, _, c in rows:
        out.append(f"| {fs} | {h} | {a:.{digits}f} | {b:.{digits}f} | {c:.{digits}f} |")
    return "\n".join(out)
