"""Componentwise L2 boosting with chronological, training-only stopping selection.

Buchen and Wohlrabe (2011), doi:10.1016/j.econlet.2011.05.040.
Each update fits one standardized predictor to residuals and applies shrinkage.
The same predictor may be revisited; this is not forward-selection OLS refitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BoostFit:
    mean: np.ndarray
    scale: np.ndarray
    intercept: float
    coefficients: np.ndarray
    gains: np.ndarray
    update_counts: np.ndarray
    path: list[dict]
    train_mse: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept + ((x - self.mean) / self.scale) @ self.coefficients


def lagged_design(
    frame: pd.DataFrame, target: str, candidates: list[str], lags: int
) -> tuple[pd.DataFrame, pd.Series, list[tuple[str, int]]]:
    """Response month t uses only observations t-1,...,t-lags.

    Target lags compete alongside candidates. Explicitly reindex the calendar so
    a missing calendar month cannot silently become the previous observation.
    """
    if not isinstance(lags, int) or isinstance(lags, bool) or lags < 1:
        raise ValueError("lags must be an integer >= 1")
    if not isinstance(frame.index, pd.PeriodIndex) or not frame.index.is_unique:
        raise ValueError("boosting requires a unique monthly PeriodIndex")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("boosting requires chronological monthly rows")
    columns = [target, *sorted(set(candidates) - {target})]
    monthly = pd.period_range(frame.index.min(), frame.index.max(), freq="M")
    data = frame.loc[:, columns].reindex(monthly)
    features = [(c, lag) for c in columns for lag in range(1, lags + 1)]
    x = pd.concat([data[c].shift(lag) for c, lag in features], axis=1)
    x.columns = pd.MultiIndex.from_tuples(features, names=["series", "lag"])
    y = data[target].rename("response")
    valid = np.isfinite(x.to_numpy()).all(axis=1) & np.isfinite(y.to_numpy())
    return x.loc[valid], y.loc[valid], features


def fit_path(
    x: np.ndarray,
    y: np.ndarray,
    *,
    steps: int,
    learning_rate: float = 0.1,
    evaluation_x: np.ndarray | None = None,
) -> tuple[BoostFit, np.ndarray | None]:
    """Fit a path; optional predictions include the intercept-only step zero."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or len(y) < 2:
        raise ValueError("x must be a matrix and y a matching vector with >=2 rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("boosting inputs must be finite")
    if not isinstance(steps, int) or steps < 0 or not 0 < learning_rate <= 1:
        raise ValueError("steps must be >=0 and learning_rate must be in (0,1]")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    constant = scale <= np.finfo(float).eps
    scale[constant] = 1.0
    z = np.ascontiguousarray((x - mean) / scale)
    z[:, constant] = 0.0
    norms = np.einsum("ij,ij->j", z, z)
    usable = norms > np.finfo(float).eps
    denominator = np.where(usable, norms, 1.0)
    intercept = float(y.mean())
    residual = y - intercept
    coef = np.zeros(x.shape[1])
    gains = np.zeros(x.shape[1])
    counts = np.zeros(x.shape[1], dtype=int)
    mse = [float(np.mean(residual**2))]
    path = []
    predictions = None
    if evaluation_x is not None:
        evaluation_x = np.asarray(evaluation_x, dtype=float)
        if evaluation_x.ndim != 2 or evaluation_x.shape[1] != x.shape[1]:
            raise ValueError("evaluation_x has an incompatible shape")
        if not np.isfinite(evaluation_x).all():
            raise ValueError("evaluation_x must be finite")
        evaluation_z = (evaluation_x - mean) / scale
        predictions = np.full((len(evaluation_x), steps + 1), intercept)
    for iteration in range(1, steps + 1):
        dots = z.T @ residual
        improvement = np.where(usable, dots**2 / denominator, 0.0)
        j = int(np.argmax(improvement))
        update = learning_rate * dots[j] / denominator[j] if usable[j] else 0.0
        before = float(residual @ residual)
        residual -= update * z[:, j]
        gain = max(0.0, before - float(residual @ residual))
        coef[j] += update
        gains[j] += gain
        if gain > 0:
            counts[j] += 1
        mse.append(float(np.mean(residual**2)))
        path.append(
            {
                "iteration": iteration,
                "feature": j,
                "update": float(update),
                "sse_reduction": gain,
                "train_mse": mse[-1],
            }
        )
        if predictions is not None:
            predictions[:, iteration] = predictions[:, iteration - 1] + update * evaluation_z[:, j]
    return BoostFit(mean, scale, intercept, coef, gains, counts, path, np.array(mse)), predictions


def select_steps(
    x: np.ndarray, y: np.ndarray, *, max_steps: int, learning_rate: float, cv_folds: int
) -> tuple[int, list[dict], list[dict]]:
    """Expanding-window CV inside the provided training sample; never outer val/test.

    Initial prefix is half the usable rows (at least 24); the remaining rows are
    partitioned into non-overlapping, consecutive validation blocks.
    Standardization is refitted on each fold's training prefix.
    """
    if not isinstance(cv_folds, int) or cv_folds < 1:
        raise ValueError("cv_folds must be >=1")
    first = max(24, len(y) // 2)
    if len(y) - first < cv_folds:
        raise ValueError("not enough training rows for chronological boosting cross-validation")
    bounds = np.linspace(first, len(y), cv_folds + 1, dtype=int)
    squared_errors = np.zeros(max_steps + 1)
    count = 0
    fold_info = []
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        _, prediction = fit_path(
            x[:start],
            y[:start],
            steps=max_steps,
            learning_rate=learning_rate,
            evaluation_x=x[start:end],
        )
        squared_errors += ((y[start:end, None] - prediction) ** 2).sum(axis=0)
        count += int(end - start)
        fold_info.append(
            {
                "train_rows": int(start),
                "validation_start_row": int(start),
                "validation_end_row": int(end - 1),
            }
        )
    cv_mse = squared_errors / count
    best = int(np.argmin(cv_mse))  # earliest step wins exact ties, including step zero
    curve = [{"iteration": i, "cv_mse": float(v)} for i, v in enumerate(cv_mse)]
    return best, curve, fold_info
