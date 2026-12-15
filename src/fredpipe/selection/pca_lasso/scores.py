"""Common and residual predictive scores for a training-only, monthly panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import lasso_path
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits

_RATIOS = np.geomspace(1, 0.01, 25)


def factor_design(x, y, stop, horizon, n_factors, scaled):
    """Fit the basis on [0, stop) and project later rows using frozen weights."""
    prefix = x[:stop]
    sd = prefix.std(axis=0)
    z = (x - prefix.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    weights = np.ones(x.shape[1])
    if scaled:
        # Only pairs with observed training labels may influence the slopes.
        a = z[: stop - horizon]
        a = a - a.mean(axis=0)
        b = y[horizon:stop]
        ss = np.sum(a * a, axis=0)
        weights = np.divide(a.T @ (b - b.mean()), ss, out=np.zeros_like(ss), where=ss > 1e-12)
    weighted = z * weights
    _, singular, vt = np.linalg.svd(weighted[:stop], full_matrices=False)
    tol = singular[0] * max(prefix.shape) * np.finfo(float).eps
    # Late-starting or duplicated columns can reduce rank in early folds.
    count = min(n_factors, int((singular > tol).sum()))
    design = np.column_stack((np.ones(len(x)), weighted @ vt[:count].T))
    return design, weights


def _residual_path(x, design, response, ratios):
    """Fit unpenalized factors first, then LASSO on standardized residuals."""
    observed = np.column_stack((x, response))
    beta = np.linalg.lstsq(design, observed, rcond=None)[0]
    resid = observed - design @ beta
    sd = resid.std(axis=0)
    usable = sd > np.sqrt(np.finfo(float).eps) * observed.std(axis=0)
    active = usable[:-1]
    coef = np.zeros((x.shape[1], len(ratios)))
    alphas = np.zeros(len(ratios))
    if usable[-1] and active.any():
        a = resid[:, :-1][:, active] / sd[:-1][active]
        b = resid[:, -1] / sd[-1]
        maximum = np.max(np.abs(a.T @ b)) / len(b)
        if maximum > np.finfo(float).eps:
            alphas, coef[active], _ = lasso_path(a, b, alphas=ratios * maximum, max_iter=100_000)
    raw = coef * sd[-1] / np.where(active, sd[:-1], 1.0)[:, None]
    return beta, raw, coef, alphas


def _common_score(x, design, y, h):
    # Project the original indicators onto the retained factors, including for scaled PCA.
    common = design @ np.linalg.lstsq(design, x, rcond=None)[0]
    a = common[:-h] - common[:-h].mean(axis=0)
    b = y[h:] - y[h:].mean()
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b)
    corr = np.divide(abs(a.T @ b), denom, out=np.zeros_like(denom), where=denom > 0)
    return corr * common.std(axis=0) / x.std(axis=0)


def score_candidates(
    frame: pd.DataFrame,
    target: pd.Series,
    *,
    n_factors: int,
    scaled: bool,
    horizons: list[int],
    cv_splits: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Tune relative penalties by expanding folds, then refit at the training end."""
    x = frame.to_numpy(dtype=float)
    y = target.to_numpy(dtype=float)
    if cv_splits >= len(y):
        raise ValueError("Too few training months for cv_splits")
    splits = list(TimeSeriesSplit(n_splits=cv_splits).split(x))
    if len(splits[0][0]) - max(horizons) <= n_factors + 1 or len(splits[0][1]) < max(horizons):
        raise ValueError("Too few training months for the requested factors, horizons and folds")
    scores = pd.DataFrame(index=frame.columns)
    details = []
    with threadpool_limits(limits=1, user_api="blas"):
        for h in horizons:
            errors = np.zeros_like(_RATIOS)
            folds = []
            for train, val in splits:
                stop = int(train[-1]) + 1
                design, _ = factor_design(x, y, stop, h, n_factors, scaled)
                fit = np.arange(stop - h)
                # First origin is the last observed training month. No response crosses the cutoff.
                check = np.arange(stop - 1, val[-1] + 1 - h)
                beta, raw, _, _ = _residual_path(x[fit], design[fit], y[fit + h], _RATIOS)
                expected = design[check] @ beta
                pred = expected[:, -1:] + (x[check] - expected[:, :-1]) @ raw
                errors += ((pred - y[check + h, None]) ** 2).sum(axis=0)
                folds.append(
                    dict(
                        fit_end=str(frame.index[stop - 1]),
                        first_scored=str(frame.index[check[0] + h]),
                        last_scored=str(frame.index[check[-1] + h]),
                    )
                )
            ratio = _RATIOS[errors.argmin()]
            design, weights = factor_design(x, y, len(y), h, n_factors, scaled)
            _, _, coef, alpha = _residual_path(x[:-h], design[:-h], y[h:], np.array([ratio]))
            scores[f"common_h{h}"] = _common_score(x, design, y, h)
            scores[f"residual_h{h}"] = abs(coef[:, 0])
            if scaled:
                scores[f"slope_h{h}"] = weights
            details.append(
                dict(
                    horizon=h,
                    n_factors=design.shape[1] - 1,
                    ratio=float(ratio),
                    alpha=float(alpha[0]),
                    folds=folds,
                )
            )
    for col in ["common", "residual"]:
        scores[col] = scores[[f"{col}_h{h}" for h in horizons]].mean(axis=1)
    return scores, details
