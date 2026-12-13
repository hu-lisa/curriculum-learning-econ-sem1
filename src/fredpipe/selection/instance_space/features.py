"""Frozen pilot estimators. Only cleaned, transformed training observations enter here."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch

FEATURES = ("spectral_entropy", "trend_strength", "seasonal_strength", "acf1", "acf12")
MIN_MONTHS = 120
EPS = 1e-12


def finite_block(frame: pd.DataFrame) -> pd.DataFrame:
    """Longest finite consecutive monthly span; earliest on equal lengths."""
    if not isinstance(frame.index, pd.PeriodIndex) or frame.index.freqstr != "M":
        raise ValueError("instance space requires a monthly PeriodIndex")
    if not frame.index.is_unique or not frame.columns.is_unique or frame.empty:
        raise ValueError("instance space requires nonempty unique months and series")
    frame = frame.sort_index()
    valid = np.isfinite(frame.to_numpy(dtype=float)).all(axis=1)
    best_start = best_len = length = 0
    previous = None
    for i, (month, good) in enumerate(zip(frame.index, valid, strict=True)):
        if good:
            length = length + 1 if previous is not None and month == previous + 1 else 1
            if length > best_len:
                best_start, best_len = i - length + 1, length
            previous = month
        else:
            length, previous = 0, None
    if best_len < MIN_MONTHS:
        raise ValueError(f"longest common finite monthly block: {best_len}; need {MIN_MONTHS}")
    return frame.iloc[best_start : best_start + best_len].copy()


def acf(x: np.ndarray, lag: int) -> float:
    y = x - x.mean()
    if not 0 < lag < len(y):
        raise ValueError("invalid ACF lag")
    denom = np.dot(y, y)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("ACF undefined for constant/nonfinite signal")
    return float(np.dot(y[lag:], y[:-lag]) / denom)


def spectral_entropy(x: np.ndarray) -> float:
    n = min(128, len(x))
    _, power = welch(
        x,
        fs=1,
        window="hann",
        nperseg=n,
        noverlap=n // 2,
        nfft=256,
        detrend="constant",
        scaling="density",
        return_onesided=True,
        average="mean",
    )
    power = np.maximum(power[1:], 0)
    total = power.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("nonpositive or nonfinite spectral power")
    p = power / total
    p = p[p > 0]
    return float(-np.dot(p, np.log(p)) / np.log(len(power)))


def strength(residual: np.ndarray, signal_without_component: np.ndarray) -> tuple[float, bool]:
    num, denom = np.var(residual), np.var(signal_without_component)
    if not np.isfinite([num, denom]).all():
        raise ValueError("nonfinite STL variance")
    if denom <= EPS:
        return 0.0, True
    return float(np.clip(1 - num / denom, 0, 1)), False


def series_features(x: np.ndarray) -> tuple[list[float], list[str]]:
    # Lazy import avoids breaking the shared auto-import for unrelated selectors.
    from statsmodels.tsa.seasonal import STL

    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < MIN_MONTHS or not np.isfinite(x).all():
        raise ValueError("feature input must be a finite 1D monthly block of at least 120 rows")
    sd = x.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0 or np.all(x == x[0]):
        raise ValueError("zero or nonfinite series variance")
    x = (x - x.mean()) / sd
    if not np.isfinite(x).all():
        raise ValueError("nonfinite standardized series")
    fit = STL(
        x,
        period=12,
        seasonal=13,
        trend=25,
        low_pass=13,
        seasonal_deg=1,
        trend_deg=1,
        low_pass_deg=1,
        seasonal_jump=1,
        trend_jump=1,
        low_pass_jump=1,
        robust=False,
    ).fit(inner_iter=5, outer_iter=0)
    if not np.isfinite([fit.trend, fit.seasonal, fit.resid]).all():
        raise ValueError("nonfinite STL components")
    trend, tflag = strength(fit.resid, x - fit.seasonal)
    seasonal, sflag = strength(fit.resid, x - fit.trend)
    values = [spectral_entropy(x), trend, seasonal, acf(x, 1), acf(x, 12)]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite feature vector")
    flags = [
        name
        for name, flag in [
            ("trend_small_denominator", tflag),
            ("seasonal_small_denominator", sflag),
        ]
        if flag
    ]
    return values, flags


def feature_table(block: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    rows, flags = [], {}
    for name in sorted(block.columns):
        try:
            values, notes = series_features(block[name].to_numpy(dtype=float))
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}; candidate universe not modified") from exc
        rows.append(values)
        if notes:
            flags[name] = notes
    return pd.DataFrame(rows, index=sorted(block.columns), columns=FEATURES), flags
