"""Plots: DTW warping paths, error vs k with a random-k band, group mix (F28, F47)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: plots are only written to files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colour-blind-safe palette (Okabe–Ito), fixed assignment so a selector keeps its colour.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
GREY = "#8C8C8C"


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
