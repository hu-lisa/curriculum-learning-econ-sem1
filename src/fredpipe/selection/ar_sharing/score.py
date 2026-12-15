"""Score the change in shared-date target forecasts when AR slopes can be pooled."""

from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .fit import ARDesign, fit_pair, fit_single, make_design, predict
from .windows import expanding_folds, lagged_rows, standardize_fold

_METRICS = ("mae", "mse")


def _fit_design(
    values: pd.Series, scale: float, start: int, lags: int, min_fit_rows: int
) -> ARDesign:
    if not np.isfinite(scale):
        raise ValueError("no usable fit history")
    if scale == 0:
        raise ValueError("constant in fit months")
    return make_design(values.iloc[:start].to_numpy(), lags, min_fit_rows)


def _errors(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = truth - prediction
    mae, mse = float(np.mean(np.abs(residual))), float(np.mean(residual**2))
    if not np.isfinite([mae, mse]).all():
        raise ValueError("nonfinite forecast error")
    return {"mae": mae, "mse": mse}


def _aggregate(rows: list[dict], weights: list[int]) -> dict[str, float]:
    return {key: float(np.average([row[key] for row in rows], weights=weights)) for key in _METRICS}


def _gain(mae: float, baseline: float) -> float | None:
    return 100 * (1 - mae / baseline) if baseline > 0 else None


def score_candidates(
    raw: pd.DataFrame,
    target: str,
    *,
    lags: int,
    n_blocks: int,
    block_months: int,
    min_fit_rows: int,
    outliers: str,
    pooling_strength: float | None,
    ridge_strength: float,
) -> dict:
    """Fit on expanding prefixes. Score every candidate on the same raw target responses."""
    folds = expanding_folds(len(raw), n_blocks, block_months, lags, min_fit_rows)
    fold_metrics = []
    pairs: dict[str, list[dict]] = {name: [] for name in raw if name != target}
    excluded = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for fold in folds:
            fit_end = str(raw.index[fold.start - 1])
            z, center, scale = standardize_fold(raw, fold, outliers)
            y = z[target]
            try:
                target_ar = _fit_design(y, scale[target], fold.start, lags, min_fit_rows)
                independent = fit_single(target_ar)
                ridge = fit_single(target_ar, ridge_strength)
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"Target {target} through {fit_end}: {exc}") from exc

            # This block has exactly p earlier months available for its first forecast.
            x, _ = lagged_rows(y.iloc[fold.start - lags :].to_numpy(), lags)
            truth = raw[target].iloc[fold.start : fold.stop].to_numpy()
            usable = np.isfinite(truth) & np.isfinite(x).all(axis=1)
            x, truth = x[usable], truth[usable]
            if not len(truth):
                raise ValueError(f"Target {target} after {fit_end}: no scorable months")

            target_only = _errors(truth, predict(x, independent, center[target], scale[target]))
            target_ridge = _errors(truth, predict(x, ridge, center[target], scale[target]))
            fold_metrics.append(
                {
                    "fit_end": fit_end,
                    "score_start": str(raw.index[fold.start]),
                    "score_end": str(raw.index[fold.stop - 1]),
                    "n_target_fit": len(target_ar.y),
                    "n_scored": len(truth),
                    "target_only": target_only,
                    "target_ridge": target_ridge,
                    "zero": _errors(truth, np.zeros(len(truth))),
                }
            )
            for name, records in pairs.items():
                if name in excluded:
                    continue
                try:
                    auxiliary = _fit_design(z[name], scale[name], fold.start, lags, min_fit_rows)
                    coef, _ = fit_pair(target_ar, auxiliary, pooling_strength)
                    errors = _errors(truth, predict(x, coef, center[target], scale[target]))
                except (ValueError, np.linalg.LinAlgError) as exc:
                    excluded[name] = {"fit_end": fit_end, "reason": str(exc)}
                    continue
                records.append(
                    {
                        "fit_end": fit_end,
                        "n_aux_fit": len(auxiliary.y),
                        **errors,
                        "gain_pct": _gain(errors["mae"], target_only["mae"]),
                    }
                )

    weights = [block["n_scored"] for block in fold_metrics]
    baselines = {
        name: _aggregate([block[name] for block in fold_metrics], weights)
        for name in ("target_only", "target_ridge", "zero")
    }
    ref, ridge = baselines["target_only"]["mae"], baselines["target_ridge"]["mae"]
    if ref == 0:
        raise ValueError(f"Target {target} has zero AR backtest MAE. Percent gains are undefined.")
    candidates = {}
    for name, records in pairs.items():
        if name in excluded:
            continue
        errors = _aggregate(records, weights)
        candidates[name] = {
            **errors,
            "gain_pct": _gain(errors["mae"], ref),
            "gain_vs_ridge_pct": _gain(errors["mae"], ridge),
            "blocks_helped": sum((row["gain_pct"] or 0) > 0 for row in records),
            "folds": records,
        }
    return {
        "pooling_strength": pooling_strength,
        "ridge_strength": ridge_strength,
        "n_scored_months": sum(weights),
        "n_positive": sum(candidate["gain_pct"] > 0 for candidate in candidates.values()),
        "baselines": baselines,
        "folds": fold_metrics,
        "candidates": candidates,
        "excluded": excluded,
    }
