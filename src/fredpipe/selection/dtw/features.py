"""Franses & Wiemann (2020) point features and the non-positive guard (F22–F24).

For each point i of a series x (endpoints dropped, so i = 1 … n−2):

- local features:  [(x_i − x_{i−1}) / x_{i−1},  (x_{i+1} − x_i) / x_i]
- global features: [(x_i − x̄_{<i}) / x̄_{<i},  (x_i − x̄_{>i}) / x̄_{>i}]

where x̄_{<i} and x̄_{>i} are the means of the earlier and later points **within the window
passed in** (the selector passes training months only, so "later points" never reach into
val/test; F23).

Non-positive guard, ``diff`` mode (F24): differences instead of growth rates and plain
deviations instead of relative ones, computed on z-normalised values.
"""

from __future__ import annotations

import numpy as np

MIN_POINTS = 3  # endpoints are dropped, so at least one point must remain


def znorm(x: np.ndarray) -> np.ndarray:
    """Z-normalise with the series' own mean and (population) standard deviation."""
    x = np.asarray(x, dtype=float)
    sd = x.std()
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("cannot z-normalise a constant series")
    return (x - x.mean()) / sd


def has_nonpositive(x: np.ndarray) -> bool:
    """True if any value is ≤ 0 (growth-rate features are then undefined or misleading)."""
    return bool(np.any(np.asarray(x, dtype=float) <= 0))


def fw_features(x: np.ndarray, mode: str = "growth") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(local, global_)``, each of shape (n−2, 2).

    ``mode="growth"`` is the paper's definition (needs x > 0); ``mode="diff"`` is the fallback
    (the caller passes z-normalised values).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < MIN_POINTS:
        raise ValueError(f"Franses-Wiemann features need at least {MIN_POINTS} points, got {n}")
    if mode == "growth" and has_nonpositive(x):
        raise ValueError("growth features need strictly positive values")
    csum = np.cumsum(x)
    idx = np.arange(1, n - 1)
    mean_before = csum[idx - 1] / idx  # mean of x[0:i]
    mean_after = (csum[-1] - csum[idx]) / (n - 1 - idx)  # mean of x[i+1:]
    xi, prev, nxt = x[1:-1], x[:-2], x[2:]
    if mode == "growth":
        local = np.column_stack([(xi - prev) / prev, (nxt - xi) / xi])
        global_ = np.column_stack(
            [(xi - mean_before) / mean_before, (xi - mean_after) / mean_after]
        )
    elif mode == "diff":
        local = np.column_stack([xi - prev, nxt - xi])
        global_ = np.column_stack([xi - mean_before, xi - mean_after])
    else:
        raise ValueError(f"unknown feature mode {mode!r}")
    return local, global_


def fw_cost_matrix(
    fx: tuple[np.ndarray, np.ndarray],
    fy: tuple[np.ndarray, np.ndarray],
    w_local: float = 1.0,
    w_global: float = 1.0,
) -> np.ndarray:
    """d(i, j) = w_local · ‖L_x(i) − L_y(j)‖₁ + w_global · ‖G_x(i) − G_y(j)‖₁."""
    (lx, gx), (ly, gy) = fx, fy
    loc = np.abs(lx[:, None, :] - ly[None, :, :]).sum(axis=2)
    glo = np.abs(gx[:, None, :] - gy[None, :, :]).sum(axis=2)
    return w_local * loc + w_global * glo
