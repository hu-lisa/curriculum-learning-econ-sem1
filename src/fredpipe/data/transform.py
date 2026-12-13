"""FRED-MD tcode transforms and the levels / log-levels view (F7, F11; SPEC.md §3.1).

tcodes (McCracken & Ng 2016):

====  ==============================
1     x_t
2     Δx_t
3     Δ²x_t
4     log x_t
5     Δ log x_t
6     Δ² log x_t
7     Δ(x_t / x_{t-1} − 1)
====  ==============================

Every transform uses only months ``<= t``, so applying it to the whole history leaks nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: The most months any tcode consumes at the start of a series (tcodes 3, 6, 7).
MAX_TCODE_LAG = 2
LOG_TCODES = (4, 5, 6)


def _safe_log(x: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=x.index, dtype=float, name=x.name)
    pos = x > 0
    out[pos] = np.log(x[pos])
    return out


def apply_tcode(x: pd.Series, tcode: int) -> pd.Series:
    """Apply one FRED-MD transformation code to a level series. Non-positive values under a log
    transform become NaN (and are then treated as missing by the cleaning step)."""
    x = x.astype(float)
    if tcode == 1:
        return x.copy()
    if tcode == 2:
        return x.diff()
    if tcode == 3:
        return x.diff().diff()
    if tcode == 4:
        return _safe_log(x)
    if tcode == 5:
        return _safe_log(x).diff()
    if tcode == 6:
        return _safe_log(x).diff().diff()
    if tcode == 7:
        return (x / x.shift(1) - 1.0).diff()
    raise ValueError(f"unknown tcode {tcode}")


def transform_frame(levels: pd.DataFrame, tcodes: pd.Series) -> pd.DataFrame:
    """Apply each column's tcode. Columns keep their order; the index is unchanged (the first
    months are NaN where the transform needs lags; F11 alignment trims them)."""
    return pd.DataFrame(
        {c: apply_tcode(levels[c], int(tcodes[c])) for c in levels.columns}, index=levels.index
    )


def log_levels_view(levels: pd.DataFrame, tcodes: pd.Series) -> pd.DataFrame:
    """The log-levels view (SPEC.md §3.1): log only for series whose tcode is 4, 5 or 6 **and**
    whose (non-missing) values in ``levels`` are all positive; other series keep raw levels.

    Positivity is judged on the frame passed in, so a selector calling this on its
    training-only input never looks at later months.
    """
    out = levels.astype(float).copy()
    for c in levels.columns:
        vals = levels[c].dropna()
        if int(tcodes[c]) in LOG_TCODES and len(vals) and (vals > 0).all():
            out[c] = np.log(levels[c])
    return out


def get_view(
    name: str, levels: pd.DataFrame, transformed: pd.DataFrame, tcodes: pd.Series
) -> pd.DataFrame:
    """Return the named data view: ``levels``, ``log_levels`` or ``transformed``."""
    if name == "levels":
        return levels
    if name == "log_levels":
        return log_levels_view(levels, tcodes)
    if name == "transformed":
        return transformed
    raise ValueError(f"unknown view {name!r}; use levels, log_levels or transformed")
