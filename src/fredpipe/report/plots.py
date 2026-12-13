"""Plots: DTW warping paths, error vs k with a random-k band, group mix (F28, F47)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: plots are only written to files
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical palette in a fixed order (validated: adjacent-pair CVD ΔE >= 10 in light mode).
# Slots are assigned to entities (selector, FRED-MD group) in a fixed order, never by rank.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#8C8C8C"
TEXT = "#191919"
TEXT2 = "#666666"
GROUP_LABELS = {
    0: "0 Unknown",
    1: "1 Output & income",
    2: "2 Labor market",
    3: "3 Housing",
    4: "4 Consumption, orders, inv.",
    5: "5 Money & credit",
    6: "6 Interest & FX rates",
    7: "7 Prices",
    8: "8 Stock market",
}


def plot_warping_path(
    target_values: np.ndarray,
    cand_values: np.ndarray,
    path: np.ndarray,
    *,
    target: str,
    candidate: str,
    distance: float,
    avg_lag: float,
    window: int | None,
    path_out: Path,
) -> None:
    """Two panels: the two series with matched points joined, and the path in the (i, j) plane."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    off = (np.nanmax(target_values) - np.nanmin(cand_values)) + 1.0
    t = np.arange(len(target_values))
    c = np.arange(len(cand_values))
    step = max(1, len(path) // 60)
    for i, j in path[::step]:
        ax1.plot([i, j], [target_values[i], cand_values[j] - off], color=GREY, lw=0.5, alpha=0.6)
    ax1.plot(t, target_values, color=PALETTE[0], lw=1.4, label=f"{target} (target)")
    ax1.plot(c, cand_values - off, color=PALETTE[1], lw=1.4, label=f"{candidate} (shifted down)")
    ax1.set_xlabel("month index in training window")
    ax1.set_yticks([])
    ax1.legend(loc="upper left", frameon=False, fontsize=8)
    ax1.set_title(
        f"{candidate} vs {target}: distance {distance:.4g}, avg lag {avg_lag:+.2f} mo", fontsize=10
    )
    for s in ("top", "right", "left"):
        ax1.spines[s].set_visible(False)

    ax2.plot(path[:, 1], path[:, 0], color=PALETTE[1], lw=1.2)
    n = max(len(target_values), len(cand_values))
    ax2.plot([0, n], [0, n], color=GREY, lw=0.8, ls="--")
    if window is not None:
        ax2.fill_between(
            [0, n], [-window, n - window], [window, n + window], color=GREY, alpha=0.12, lw=0
        )
    ax2.set_xlim(0, len(cand_values))
    ax2.set_ylim(0, len(target_values))
    ax2.set_xlabel(f"{candidate} index j")
    ax2.set_ylabel(f"{target} index i")
    ax2.set_title("warping path (band = window)", fontsize=10)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path_out, dpi=110)
    plt.close(fig)


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def _label_line_ends(ax, ends: list[list], min_gap_pt: float = 12.0) -> None:
    """Direct labels at line ends, spaced at least ``min_gap_pt`` points apart vertically.

    Call after every artist is drawn: the y-limits are frozen first so spacing holds.
    """
    if not ends:
        return
    ax.set_ylim(ax.get_ylim())
    fig = ax.figure
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    pts = [(ax.transData.transform((x, y))[1] * to_pt, x, y, name) for y, x, name in ends]
    pts.sort()
    placed: list[float] = []
    for ypt, *_ in pts:
        placed.append(max(ypt, placed[-1] + min_gap_pt) if placed else ypt)
    for (ypt, x, y, name), target_pt in zip(pts, placed, strict=True):
        ax.annotate(
            name,
            (x, y),
            xytext=(8, target_pt - ypt),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
            annotation_clip=False,
        )


def plot_error_vs_k(
    lines: dict[str, pd.DataFrame],
    points: dict[str, tuple[float, float, float]],
    band: pd.DataFrame | None,
    ar_rmse: float | None,
    *,
    target: str,
    path_out: Path,
    metric_label: str = "test RMSE (transformed target)",
) -> None:
    """Error vs k.

    ``lines``: selector → frame with columns k, mean, sd (ranking selectors, mean over seeds).
    ``points``: label → (k, mean, sd) for subset/derived results (placed at their size).
    ``band``: random-k frame with columns k, mean, q10, q90 (over draws, after averaging seeds).
    ``ar_rmse``: AR(p) benchmark, drawn as a horizontal reference line.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5))
    _style(ax)
    if band is not None and len(band):
        ax.fill_between(
            band["k"],
            band["q10"],
            band["q90"],
            color=GREY,
            alpha=0.22,
            lw=0,
            label="random-k, 10–90% of draws",
        )
        ax.plot(band["k"], band["mean"], color=GREY, lw=2, marker="o", ms=5, label="random-k mean")
    ends = []
    for slot, (name, df) in enumerate(lines.items()):
        col = PALETTE[slot % len(PALETTE)]
        ax.errorbar(
            df["k"],
            df["mean"],
            yerr=df["sd"].fillna(0),
            color=col,
            lw=2,
            marker="o",
            ms=6,
            capsize=3,
            elinewidth=1,
            label=name,
        )
        ends.append([float(df["mean"].iloc[-1]), float(df["k"].iloc[-1]), name])
    for j, (name, (k, m, sd)) in enumerate(points.items()):
        col = PALETTE[(len(lines) + j) % len(PALETTE)]
        ax.errorbar(
            [k],
            [m],
            yerr=[0 if sd != sd else sd],
            color=col,
            marker="D",
            ms=8,
            capsize=3,
            ls="none",
            mec="white",
            mew=1.5,
            label=name,
        )
        ax.annotate(name, (k, m), xytext=(7, 6), textcoords="offset points", fontsize=9, color=TEXT)
    if ar_rmse is not None:
        ax.axhline(ar_rmse, color=TEXT, ls="--", lw=1.2, label=f"AR benchmark ({ar_rmse:.4g})")
    _label_line_ends(ax, ends)
    ax.set_xlabel("k = number of extra series in training", color=TEXT, fontsize=10)
    ax.set_ylabel(metric_label, color=TEXT, fontsize=10)
    ax.set_title(
        f"{target}: forecast error vs number of selected series",
        color=TEXT,
        fontsize=12,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(path_out, dpi=130)
    plt.close(fig)


def plot_group_mix(shares: pd.DataFrame, *, target: str, path_out: Path) -> None:
    """Stacked horizontal bars of FRED-MD group shares.

    ``shares``: index = bar label (e.g. "dtw, k=10", "candidate pool"), columns = group ids,
    values = shares summing to 1 per row.
    """
    groups = [g for g in sorted(shares.columns) if shares[g].sum() > 0]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(shares) + 1.8))
    left = np.zeros(len(shares))
    y = np.arange(len(shares))[::-1]
    for g in groups:
        col = GREY if g == 0 else PALETTE[(g - 1) % len(PALETTE)]
        vals = shares[g].to_numpy(float)
        ax.barh(
            y,
            vals,
            left=left,
            color=col,
            edgecolor="white",
            linewidth=2,
            height=0.7,
            label=GROUP_LABELS.get(g, str(g)),
        )
        for yi, (l0, v) in enumerate(zip(left, vals, strict=True)):
            if v >= 0.12:
                ax.text(
                    l0 + v / 2,
                    y[yi],
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(shares.index, fontsize=9, color=TEXT)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=9, left=False)
    ax.set_xlabel("share of selected series", color=TEXT, fontsize=10)
    ax.set_title(
        f"{target}: FRED-MD group mix of selections vs the candidate pool",
        color=TEXT,
        fontsize=12,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    fig.savefig(path_out, dpi=130, bbox_inches="tight")
    plt.close(fig)
