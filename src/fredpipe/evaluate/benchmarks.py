"""Benchmark forecasts on the test months (F42; SPEC.md §3.7).

Inputs are the target's CLEANED transformed series (the same values the model sees); the truth
(``y_true``) is the RAW transformed series when given (tcode applied, no outlier removal, no
filling: the published data):

- ``random_walk``: ŷ_{t} = y_{t−1}
- ``mean``: the training-period mean
- ``ar``: OLS AR(p) fitted on the training period; p by BIC (max 12) or fixed. Coefficients
  stay fixed and each one-step forecast uses the actual lagged values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

AR_MAX_ORDER = 12


@dataclass(frozen=True)
class ARFit:
    """AR(p) coefficients: ``intercept`` and ``phi[0..p-1]`` for lags 1..p."""

    p: int
    intercept: float
    phi: np.ndarray
    bic: dict[int, float]


def _lag_matrix(y: np.ndarray, p: int, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Design matrix [1, y_{t-1}, ..., y_{t-p}] and response y_t for t = start..n-1."""
    rows = np.arange(start, len(y))
    X = np.column_stack([np.ones(len(rows))] + [y[rows - i] for i in range(1, p + 1)])
    return X, y[rows]


def fit_ar(y_train: np.ndarray, order: str | int = "bic", max_order: int = AR_MAX_ORDER) -> ARFit:
    """Fit AR(p) by OLS on training data.

    With ``order="bic"`` every p in 1..max_order is fitted on the same sample (t ≥ max_order) so
    the BIC values are comparable; the chosen p is then refitted on all usable training months.
    """
    y = np.asarray(y_train, dtype=float)
    if np.isnan(y).any():
        raise ValueError("AR fit needs a complete training series")
    bic: dict[int, float] = {}
    if order == "bic":
        for p in range(1, max_order + 1):
            X, t = _lag_matrix(y, p, max_order)
            beta, *_ = np.linalg.lstsq(X, t, rcond=None)
            resid = t - X @ beta
            n = len(t)
            bic[p] = float(n * np.log(resid @ resid / n) + (p + 1) * np.log(n))
        p = min(bic, key=bic.get)
    else:
        p = int(order)
    X, t = _lag_matrix(y, p, p)
    beta, *_ = np.linalg.lstsq(X, t, rcond=None)
    return ARFit(p=p, intercept=float(beta[0]), phi=beta[1:].copy(), bic=bic)


def ar_forecast(y: pd.Series, fit: ARFit, dates: pd.PeriodIndex) -> pd.Series:
    """One-step forecasts for ``dates`` from actual lags in ``y`` (fixed coefficients)."""
    pos = y.index.get_indexer(dates)
    if (pos < fit.p).any() or (pos < 0).any():
        raise ValueError("not enough history before the first forecast date")
    v = y.to_numpy(dtype=float)
    out = np.array(
        [fit.intercept + sum(fit.phi[i] * v[t - 1 - i] for i in range(fit.p)) for t in pos]
    )
    return pd.Series(out, index=dates)


def benchmark_forecasts(
    y: pd.Series,
    train: tuple[pd.Period, pd.Period],
    test: tuple[pd.Period, pd.Period],
    ar_order: str | int = "bic",
    truth: pd.Series | None = None,
) -> tuple[pd.DataFrame, ARFit]:
    """Forecast every test month with random walk, training mean and AR(p).

    ``y`` (cleaned) feeds the forecasts and the AR fit; ``truth`` (default: ``y``) gives
    ``y_true``. Returns a frame indexed by date with columns ``y_true, random_walk, mean, ar``
    and the AR fit.
    """
    y_train = y.loc[train[0] : train[1]]
    fit = fit_ar(y_train.to_numpy(), ar_order)
    dates = y.loc[test[0] : test[1]].index
    prev = y.shift(1).loc[dates]
    df = pd.DataFrame(
        {
            "y_true": (y if truth is None else truth).reindex(dates),
            "random_walk": prev,
            "mean": float(y_train.mean()),
            "ar": ar_forecast(y, fit, dates),
        },
        index=dates,
    )
    df.index.name = "date"
    return df, fit
