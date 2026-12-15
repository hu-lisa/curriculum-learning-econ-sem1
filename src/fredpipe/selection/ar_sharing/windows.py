"""Fold boundaries, causal transformations and AR lag windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from fredpipe.data.clean import IQR_MULTIPLE, ffill_forward_only
from fredpipe.data.transform import transform_frame
from fredpipe.selection.base import SelectionInput


@dataclass(frozen=True)
class Fold:
    """Fit on rows before start and score response rows from start to stop (exclusive)."""

    start: int
    stop: int


def expanding_folds(
    n_months: int, n_blocks: int, block_months: int, lags: int, min_fit_rows: int
) -> list[Fold]:
    first = n_months - n_blocks * block_months
    if first - lags < min_fit_rows:
        raise ValueError("Too few training months for the requested AR fit and scoring blocks")
    return [Fold(start, start + block_months) for start in range(first, n_months, block_months)]


def transform_training_levels(inp: SelectionInput) -> pd.DataFrame:
    """Rebuild transformed values from levels so outer-fit imputation stays out of the folds."""
    names = [inp.target, *sorted(inp.candidates)]
    levels = inp.levels[names]
    if not levels.index.equals(pd.period_range(inp.train_start, inp.train_end, freq="M")):
        raise ValueError("AR sharing requires consecutive training months only")
    raw = transform_frame(levels.replace([np.inf, -np.inf], np.nan), inp.metadata["tcode"])
    return raw.replace([np.inf, -np.inf], np.nan)


def standardize_fold(
    raw: pd.DataFrame, fold: Fold, outliers: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Apply fit-prefix outlier and scale estimates, carrying only past values into gaps."""
    values = raw.iloc[: fold.stop]
    if outliers == "iqr10":
        prefix = values.iloc[: fold.start]
        iqr = prefix.quantile(0.75) - prefix.quantile(0.25)
        distance = (values - prefix.median()).abs()
        values = values.mask(distance.gt(IQR_MULTIPLE * iqr) & (iqr > 0))
    values = ffill_forward_only(values)
    prefix = values.iloc[: fold.start]
    center = prefix.mean()
    scale = prefix.std(ddof=0).mask(prefix.min() == prefix.max(), 0)
    return (values - center) / scale.where(scale > 0), center, scale


def lagged_rows(values: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Return AR predictors ordered lag 1 to lag p, paired with their next observation."""
    windows = sliding_window_view(values, lags + 1)
    return windows[:, :-1][:, ::-1], windows[:, -1]
