"""Figures shared by the studies: label-efficiency curves, hold-out vs random split, and
per-area scores. Colours are fixed per feature set so a model looks the same everywhere."""
from __future__ import annotations

import numpy as np
import pandas as pd

PALETTE = ["#2f6db5", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#a6761d", "#666666"]


def colours(names) -> dict:
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(sorted(names))}


def label_curve(res: pd.DataFrame, metric: str, path, title: str, head: str | None = None, ylabel=None):
    """Score vs number of training labels, spatial hold-out (solid) and random split (dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res if head is None else res[res["head"] == head]
    # best head per feature set at full budget on the spatial split, then follow that head
    if head is None:
        full = r[(r["split"] == "spatial") & (r["budget"] == "all")]
        best = full.groupby(["features", "head"])[metric].mean().reset_index()
        best = best.loc[best.groupby("features")[metric].idxmax()].set_index("features")["head"]
        r = r[r.apply(lambda x: best.get(x["features"]) == x["head"], axis=1)]
    col = colours(r["features"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for (fs, split), g in r.groupby(["features", "split"]):
        s = g.groupby("budget").agg(n=("n_train", "mean"), m=(metric, "mean"), sd=(metric, "std")).sort_values("n")
        ls = "-" if split == "spatial" else "--"
        lab = f"{fs}" + ("" if split == "spatial" else " (random split)")
        ax.plot(s["n"], s["m"], ls, marker="o", color=col[fs], label=lab, lw=2 if split == "spatial" else 1.2,
                alpha=1 if split == "spatial" else 0.6)
        if split == "spatial":
            ax.fill_between(s["n"], s["m"] - s["sd"], s["m"] + s["sd"], color=col[fs], alpha=0.12)
    ax.set_xscale("log")
    ax.set_xlabel("training labels")
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def by_area(res: pd.DataFrame, metric: str, path, title: str, ylabel=None):
    """Spatial hold-out score per held-out area, best head per feature set, full budget."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res[(res["split"] == "spatial") & (res["budget"] == "all")]
    best = r.groupby(["features", "head"])[metric].mean().reset_index()
    best = best.loc[best.groupby("features")[metric].idxmax()]
    r = r.merge(best[["features", "head"]], on=["features", "head"])
    t = r.groupby(["fold", "features"])[metric].mean().unstack()
    col = colours(t.columns)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    w = 0.8 / len(t.columns)
    x = np.arange(len(t.index))
    for i, fs in enumerate(t.columns):
        ax.bar(x + i * w - 0.4 + w / 2, t[fs], w, color=col[fs], label=fs)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x, t.index)
    ax.set_xlabel("held-out area")
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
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
