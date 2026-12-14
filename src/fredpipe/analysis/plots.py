"""Plots for the DTW experiment analyses (Q1 heatmap and enrichment, Q2 cutoff curve)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.report.plots import GREY, GROUP_LABELS, PALETTE, TEXT, TEXT2, _style, plt


def group_label(g) -> str:
    """FRED-MD group id -> short label (falls back to str)."""
    try:
        return GROUP_LABELS[int(g)]
    except (KeyError, TypeError, ValueError):
        return str(g)


def plot_distance_heatmap(
    distance: pd.DataFrame, groups: pd.Series, title: str, path_out: Path
) -> None:
    """Distance matrix ordered by group (vintage order inside a group), group boundaries drawn.

    One-hue sequential scale, dark = close. Colours are clipped to the 2nd–98th percentile of
    the off-diagonal distances so a few far pairs do not wash out the rest; the colour bar says so.
    """
    order = sorted(distance.index, key=lambda s: (int(groups[s]), list(distance.index).index(s)))
    d = distance.loc[order, order].to_numpy(float)
    n = len(order)
    off = d[~np.eye(n, dtype=bool)]
    lo, hi = np.percentile(off, [2, 98])
    shown = d.copy()
    np.fill_diagonal(shown, np.nan)
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    cmap = plt.get_cmap("Blues_r").with_extremes(bad="white")
    im = ax.imshow(shown, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    g = groups.reindex(order).astype(int).to_numpy()
    edges = np.flatnonzero(np.diff(g)) + 0.5
    for e in edges:
        ax.axhline(e, color=TEXT, lw=0.8)
        ax.axvline(e, color=TEXT, lw=0.8)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    ends = np.r_[starts[1:], n]
    centres = (starts + ends - 1) / 2
    labels = [f"{group_label(g[s])} ({e - s})" for s, e in zip(starts, ends, strict=True)]
    ax.set_xticks(centres, [lab.split(" ", 1)[0] for lab in labels], fontsize=9, color=TEXT2)
    ax.set_yticks(centres, labels, fontsize=8, color=TEXT2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_color(GREY)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("distance (colours clipped to 2nd–98th percentile)", fontsize=8, color=TEXT2)
    cb.ax.tick_params(labelsize=8, colors=TEXT2)
    ax.set_xlabel("FRED-MD group (series in vintage order within a group)", fontsize=9, color=TEXT2)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_enrichment_by_group(stats: dict[str, pd.DataFrame], ks: list[int], path_out: Path) -> None:
    """Own-group share among the k nearest, per FRED-MD group, one panel per distance.

    Bars = observed (one colour per k, fixed order); a grey tick on each bar = the permutation
    mean (what random labels give). ``stats`` maps a panel title to an :func:`alignment_tests`
    table run with group labels.
    """
    names = list(stats)
    fig, axes = plt.subplots(
        1, len(names), figsize=(6.2 * len(names), 4.4), sharey=True, squeeze=False
    )
    width = 0.8 / len(ks)
    for ax, name in zip(axes[0], names, strict=True):
        t = stats[name]
        t = t[(t.statistic == "own_group_share") & (t.group != "all")]
        groups = sorted(t["group"].unique(), key=lambda g: int(g))
        x = np.arange(len(groups))
        for i, k in enumerate(ks):
            tk = t[t["k"] == k].set_index("group").reindex(groups)
            xs = x - 0.4 + width * (i + 0.5)
            ax.bar(
                xs,
                tk["observed"],
                width=width * 0.92,
                color=PALETTE[i % len(PALETTE)],
                label=f"k = {k}",
                edgecolor="white",
                linewidth=0.5,
            )
            ax.hlines(
                tk["perm_mean"],
                xs - width * 0.42,
                xs + width * 0.42,
                color=TEXT2,
                lw=1.6,
                label="permutation mean" if i == 0 else None,
            )
        ax.set_xticks(x, [group_label(g) for g in groups], rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(name, fontsize=10, color=TEXT, loc="left")
        _style(ax)
    axes[0][0].set_ylabel("share of the k nearest in own group", fontsize=9, color=TEXT2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", ncol=len(ks) + 1)
    fig.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.close(fig)

