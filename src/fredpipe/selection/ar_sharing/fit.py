"""Least-squares fits with separate intercepts and optional sharing of AR slopes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .windows import lagged_rows


@dataclass(frozen=True)
class ARDesign:
    """Centered regression, scaled by sqrt(row count) so residual sums represent mean loss."""

    x: np.ndarray
    y: np.ndarray
    lag_means: np.ndarray
    response_mean: float

    def coefficients(self, slopes: np.ndarray) -> np.ndarray:
        """Profile out the intercept separately for each series."""
        return np.r_[self.response_mean - self.lag_means @ slopes, slopes]


def make_design(values: np.ndarray, lags: int, min_fit_rows: int) -> ARDesign:
    x, y = lagged_rows(values, lags)
    usable = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x, y = x[usable], y[usable]
    n = len(y)
    if n < min_fit_rows:
        raise ValueError(f"{n} usable AR rows, requires {min_fit_rows}")
    lag_means, response_mean = x.mean(axis=0), float(y.mean())
    x = (x - lag_means) / np.sqrt(n)
    if np.linalg.matrix_rank(x) < lags:
        raise ValueError("lag design is rank deficient")
    return ARDesign(x, (y - response_mean) / np.sqrt(n), lag_means, response_mean)


def fit_single(design: ARDesign, ridge_strength: float = 0.0) -> np.ndarray:
    """Fit one series, optionally shrinking slopes toward zero for the ridge control."""
    x, y = design.x, design.y
    if ridge_strength:
        p = x.shape[1]
        x = np.vstack((x, np.eye(p) * np.sqrt(ridge_strength)))
        y = np.r_[y, np.zeros(p)]
    slopes = np.linalg.lstsq(x, y, rcond=None)[0]
    return design.coefficients(slopes)


def fit_pair(
    target: ARDesign, candidate: ARDesign, pooling_strength: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Minimize two series' mean errors plus a slope-difference penalty.

    None imposes exact equality of slopes. Zero gives two independent fits.
    """
    if pooling_strength is None:
        x = np.vstack((target.x, candidate.x))
        y = np.r_[target.y, candidate.y]
        slopes = np.linalg.lstsq(x, y, rcond=None)[0]
        return target.coefficients(slopes), candidate.coefficients(slopes)
    if pooling_strength == 0:
        return fit_single(target), fit_single(candidate)
    p = target.x.shape[1]
    penalty = np.sqrt(pooling_strength) * np.eye(p)
    x = np.block(
        [
            [target.x, np.zeros_like(target.x)],
            [np.zeros_like(candidate.x), candidate.x],
            [penalty, -penalty],
        ]
    )
    y = np.r_[target.y, candidate.y, np.zeros(p)]
    slopes = np.linalg.lstsq(x, y, rcond=None)[0]
    return target.coefficients(slopes[:p]), candidate.coefficients(slopes[p:])


def predict(x: np.ndarray, coefficients: np.ndarray, center: float, scale: float) -> np.ndarray:
    """Return one-month predictions in the target's original transformed units."""
    return center + scale * (coefficients[0] + x @ coefficients[1:])
