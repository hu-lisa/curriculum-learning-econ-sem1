"""Point-forecast metrics on the target only (F41, F43, F45; SPEC.md §3.7)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    """Root mean squared error."""
    e = np.asarray(y, float) - np.asarray(yhat, float)
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean absolute error."""
    e = np.asarray(y, float) - np.asarray(yhat, float)
    return float(np.mean(np.abs(e))) if len(e) else float("nan")


def mase_scale(y_train: np.ndarray) -> float:
    """In-sample MAE of the one-step random walk on the training period: mean |y_t − y_{t−1}|."""
    y = np.asarray(y_train, float)
    return float(np.mean(np.abs(np.diff(y))))


def mase(y: np.ndarray, yhat: np.ndarray, scale: float) -> float:
    """Mean absolute scaled error: MAE / ``scale`` (see :func:`mase_scale`)."""
    return mae(y, yhat) / scale


def score(
    y: np.ndarray, yhat: np.ndarray, scale: float, ar_rmse: float | None = None
) -> dict[str, float]:
    """RMSE, MAE, MASE and (if ``ar_rmse`` is given) RMSE relative to AR."""
    r = rmse(y, yhat)
    out = {"rmse": r, "mae": mae(y, yhat), "mase": mase(y, yhat, scale), "n": int(len(y))}
    if ar_rmse is not None:
        out["rel_rmse_ar"] = r / ar_rmse if ar_rmse > 0 else float("nan")
    return out


def score_by_regime(
    y: pd.Series,
    yhat: pd.Series,
    is_recession: pd.Series,
    scale: float,
    ar: pd.Series | None = None,
) -> dict[str, dict[str, float]]:
    """``overall``, ``recession`` and ``expansion`` scores (NBER months within the test period).

    Months where the truth ``y`` is missing are left out of every score (``n`` counts the months
    actually scored).
    """
    out = {}
    ok = y.notna().to_numpy()
    for name, mask in (
        ("overall", ok),
        ("recession", ok & is_recession.to_numpy(bool)),
        ("expansion", ok & ~is_recession.to_numpy(bool)),
    ):
        ar_rmse = rmse(y[mask], ar[mask]) if ar is not None and mask.any() else None
        out[name] = score(y[mask].to_numpy(), yhat[mask].to_numpy(), scale, ar_rmse)
    return out
