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


SELECTOR_COLOURS = {  # fixed per entity, never by rank
    "dtw": PALETTE[0],
    "correlation": PALETTE[1],
    "same_group": PALETTE[2],
    "target_only": PALETTE[3],
    "all": PALETTE[4],
}


def plot_rmse_vs_k(by: pd.DataFrame, primary: dict, target: str, path_out: Path) -> None:
    """Q2: mean test RMSE vs k (overall), symlog x so k=0 shows.

    DTW with ±1 se bars, correlation, the random-k 10–90% band of draw means and their mean,
    points for same_group, target_only and all, the AR line, and vertical lines at best_k and
    cutoff_1se. ``by`` is the ``by_selector_k`` frame; ``primary`` the F4 summary.
    """
    o = by[by.period == "overall"]
    single = o[o.draw.astype(str) != "across_draws"]
    k0 = single[single.selector == "target_only"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    _style(ax)
    band = o[(o.selector == "random_k") & (o.draw.astype(str) == "across_draws")]
    band = band.sort_values("n_selected")
    if len(band):
        ax.fill_between(
            band["n_selected"],
            band["rmse_p10_draws"],
            band["rmse_p90_draws"],
            color=GREY,
            alpha=0.22,
            lw=0,
            label="random-k, 10–90% of draws",
        )
        ax.plot(
            band["n_selected"],
            band["rmse_mean"],
            color=GREY,
            lw=1.6,
            marker="o",
            ms=4,
            label="random-k, mean of draws",
        )
    for sel in ("correlation", "dtw"):
        line = pd.concat([k0, single[single.selector == sel]]).sort_values("n_selected")
        if len(line) <= len(k0):
            continue
        kw = (
            {"yerr": line["rmse_se"].fillna(0), "capsize": 3, "elinewidth": 1}
            if sel == "dtw"
            else {}
        )
        ax.errorbar(
            line["n_selected"],
            line["rmse_mean"],
            color=SELECTOR_COLOURS[sel],
            lw=2,
            marker="o",
            ms=5,
            label=f"{sel}" + (" (±1 se)" if sel == "dtw" else ""),
            **kw,
        )
    for sel in ("same_group", "target_only", "all"):
        p = single[single.selector == sel]
        if len(p):
            ax.plot(
                p["n_selected"],
                p["rmse_mean"],
                ls="none",
                marker="D",
                ms=8,
                mec="white",
                mew=1.5,
                color=SELECTOR_COLOURS[sel],
                label=sel,
                zorder=5,
            )
    ar = o["ar_rmse"].dropna()
    if len(ar):
        ax.axhline(
            float(ar.iloc[0]),
            color=TEXT,
            ls="--",
            lw=1.1,
            label=f"AR benchmark ({float(ar.iloc[0]):.4g})",
        )
    n_sel = primary.get("n_selected", {})
    for key, style, name in (("best_k", "-", "best k"), ("cutoff_1se", ":", "1-se cutoff")):
        k = primary.get(key)
        if k is not None and k in n_sel:
            ax.axvline(n_sel[k], color=TEXT2, ls=style, lw=1.1, label=f"{name} (k={k})")
    ax.set_xscale("symlog", linthresh=1)
    ticks = sorted({float(v) for v in o["n_selected"].dropna()})
    ax.set_xticks(ticks, [str(int(t)) for t in ticks], fontsize=8)
    ax.set_xlabel(
        "k = number of extra series (symlog scale; k=0 is the target alone)",
        color=TEXT,
        fontsize=10,
    )
    ax.set_ylabel("test RMSE, mean over seeds", color=TEXT, fontsize=10)
    ax.set_title(f"{target}: test RMSE vs k", color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.close(fig)


VIEW_COLOURS = {  # fixed per entity (dtw_levels keeps v1's dtw colour)
    "dtw_levels": PALETTE[0],
    "dtw_transformed": PALETTE[6],
    "correlation": PALETTE[1],
    "target_only": PALETTE[3],
}


def plot_rmse_vs_k_views(curves: dict, target: str, path_out: Path) -> None:
    """v1 vs v1t: mean test RMSE vs k, one panel per period (overall, COVID excluded).

    DTW on levels (v1) and on the transformed view (v1t) with ±1 se bars, correlation, the
    random-k 10–90% band of draw means and their mean, target_only and AR as flat lines. Log x
    from k = 1 (k = 0 is the target_only line). Styling as :func:`plot_rmse_vs_k`.
    """
    periods = list(curves)
    fig, axes = plt.subplots(1, len(periods), figsize=(7.2 * len(periods), 5.2), squeeze=False)
    for ax, period in zip(axes[0], periods, strict=True):
        c = curves[period]
        _style(ax)
        band = c["band"][c["band"].n_selected > 0]
        if len(band):
            ax.fill_between(
                band["n_selected"],
                band["rmse_p10_draws"],
                band["rmse_p90_draws"],
                color=GREY,
                alpha=0.22,
                lw=0,
                label="random-k, 10–90% of draws",
            )
            ax.plot(
                band["n_selected"],
                band["rmse_mean"],
                color=GREY,
                lw=1.6,
                marker="o",
                ms=4,
                label="random-k, mean of draws",
            )
        for name, label in (("correlation", "correlation"),
                            ("dtw_levels", "DTW levels (v1, ±1 se)"),
                            ("dtw_transformed", "DTW transformed (v1t, ±1 se)")):  # fmt: skip
            line = c[name][c[name].n_selected > 0]
            if not len(line):
                continue
            kw = {}
            if name != "correlation":
                kw = {"yerr": line["rmse_se"].fillna(0), "capsize": 3, "elinewidth": 1}
            marker = "s" if name == "dtw_transformed" else "o"  # second cue besides hue
            ax.errorbar(line["n_selected"], line["rmse_mean"], color=VIEW_COLOURS[name], lw=2,
                        marker=marker, ms=5, label=label, **kw)  # fmt: skip
        if np.isfinite(c["target_only"]):
            ax.axhline(c["target_only"], color=VIEW_COLOURS["target_only"], lw=1.4,
                       label=f"target_only, k=0 ({c['target_only']:.4g})")  # fmt: skip
        if np.isfinite(c["ar"]):
            ax.axhline(c["ar"], color=TEXT, ls="--", lw=1.1, label=f"AR benchmark ({c['ar']:.4g})")
        ax.set_xscale("log")
        ticks = sorted({float(v) for v in c["dtw_levels"]["n_selected"] if v > 0})
        ax.set_xticks(ticks, [str(int(t)) for t in ticks], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("k = number of extra series (log scale)", color=TEXT, fontsize=10)
        ax.set_ylabel("test RMSE, mean over seeds", color=TEXT, fontsize=10)
        title = "overall" if period == "overall" else "COVID excluded (2020-03..2021-06 dropped)"
        ax.set_title(f"{target}: {title}", color=TEXT, fontsize=11, loc="left")
    axes[0][0].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
