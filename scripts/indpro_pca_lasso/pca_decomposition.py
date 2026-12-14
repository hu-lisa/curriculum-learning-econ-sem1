"""Select auxiliary series for a target and FRED-MD vintage using PCA and LASSO."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd


_TRANSFORMATION_LAGS = {1: 0, 2: 1, 3: 2, 4: 0, 5: 1, 6: 2, 7: 2}


@dataclass(frozen=True)
class FactorDecomposition:
    """Monthly target, common factors, reconstructed components, and exclusions."""

    target: pd.Series
    factors: pd.DataFrame
    common: pd.DataFrame
    idiosyncratic: pd.DataFrame
    explained_variance_ratio: pd.Series
    excluded_series: dict[str, str]


@dataclass(frozen=True)
class AuxiliaryScores:
    """Horizon-specific and average scores for the candidate auxiliary series."""

    scores: pd.DataFrame
    lasso_alphas: dict[int, float]
    paired_observations: dict[int, int]
    excluded_series: dict[str, str]


@dataclass(frozen=True)
class AuxiliarySelection:
    """Selected series with their scores, percentile ranks, and assigned groups."""

    selected: pd.DataFrame
    candidate_series: tuple[str, ...] = ()

    @property
    def series(self) -> list[str]:
        """Return the selected names in selection order."""
        return self.selected.index.tolist()


@dataclass(frozen=True)
class _PCAFit:
    means: pd.Series
    scales: pd.Series
    loadings: np.ndarray
    variance_ratios: np.ndarray

    def transform(self, values: pd.DataFrame) -> np.ndarray:
        standardized = (values[self.means.index] - self.means) / self.scales
        return standardized.to_numpy() @ self.loadings.T


@dataclass(frozen=True)
class _LassoFit:
    coefficients: np.ndarray
    alphas: np.ndarray
    factor_weights: np.ndarray
    predictor_scales: np.ndarray
    target_scale: float

    def validation_errors(
        self, values: np.ndarray, factors: np.ndarray, target: np.ndarray
    ) -> np.ndarray:
        common = factors @ self.factor_weights
        predictors = (values - common[:, :-1]) / self.predictor_scales
        predictions = common[:, -1, None] + (predictors @ self.coefficients) * self.target_scale
        return np.square(target[:, None] - predictions).sum(axis=0)


def decompose_auxiliary_series(
    csv_path: str | Path,
    target: str,
    *,
    train_end: str | pd.Timestamp,
    train_start: str | pd.Timestamp | None = None,
    n_factors: int | None = None,
) -> FactorDecomposition:
    """Read one wide monthly CSV and fit PCA through the inclusive training end.

    The CSV starts with a date column. An official ``Transform:`` row supplies
    the FRED-MD transformations. A CSV with dates on its first data row supplies
    already prepared values. Pass the target column name and a month such as
    ``'2019-12'`` for ``train_end``. The optional ``train_start`` is inclusive.

    PCA uses the complete, nonconstant auxiliary columns and records exclusions.
    The common and idiosyncratic components sum to each retained series in its
    transformed units. The returned target has the same dates as the factors.
    """
    training_panel = _training_panel(csv_path, target, train_start, train_end)
    return _decompose(training_panel, target, n_factors)


def score_auxiliary_series(
    csv_path: str | Path,
    target: str,
    *,
    train_end: str | pd.Timestamp,
    train_start: str | pd.Timestamp | None = None,
    horizons: Sequence[int] = (1, 2, 3),
    n_factors: int | None = None,
    cv_splits: int = 3,
) -> AuxiliaryScores:
    """Score each auxiliary series using monthly forecast pairs within training.

    The common score is the absolute correlation of the reconstructed common
    component with the future target, weighted by the component's standard
    deviation relative to the full auxiliary series. The idiosyncratic score is
    the absolute LASSO coefficient after removing the factors and standardizing
    both sides. Penalties are chosen on expanding chronological folds, with PCA
    and the factor regressions fitted on each fold's training prefix. This
    function requires scikit-learn and averages scores across the given horizons.
    """
    horizon_months = tuple(horizons)
    if (
        not horizon_months
        or any(isinstance(h, bool) or not isinstance(h, Integral) or h < 1 for h in horizon_months)
        or len(set(horizon_months)) != len(horizon_months)
    ):
        raise ValueError("Provide distinct positive integer forecast horizons in months.")
    horizon_months = tuple(int(h) for h in horizon_months)
    if isinstance(cv_splits, bool) or not isinstance(cv_splits, Integral) or cv_splits < 2:
        raise ValueError("cv_splits must be an integer of at least 2.")

    panel = _training_panel(csv_path, target, train_start, train_end)
    decomposition = _decompose(panel, target, n_factors)
    auxiliaries = panel[decomposition.common.columns]
    values = auxiliaries.to_numpy(dtype=np.float64)
    common = decomposition.common.to_numpy()
    weights = common.std(axis=0) / values.std(axis=0)
    factors = _factor_design(decomposition.factors.to_numpy())

    months = panel.index
    target_months = {h: months + pd.offsets.MonthBegin(h) for h in horizon_months}
    future_targets = {h: panel[target].reindex(dates).to_numpy() for h, dates in target_months.items()}
    ratios = _choose_penalties(auxiliaries, target_months, future_targets, n_factors, cv_splits)

    scores = pd.DataFrame(index=auxiliaries.columns.rename("series"))
    alphas = {}
    counts = {}
    for horizon in horizon_months:
        future = future_targets[horizon]
        paired = np.isfinite(future)
        counts[horizon] = int(paired.sum())
        if counts[horizon] <= factors.shape[1]:
            raise ValueError(f"Too few paired observations to score the {horizon}-month horizon.")
        scores[f"common_h{horizon}"] = _weighted_correlation(common[paired], future[paired], weights)
        fit = _fit_lasso(values[paired], factors[paired], future[paired], np.array([ratios[horizon]]))
        scores[f"idiosyncratic_h{horizon}"] = np.abs(fit.coefficients[:, 0])
        alphas[horizon] = float(fit.alphas[0])

    scores["common_score"] = scores[[f"common_h{h}" for h in horizon_months]].mean(axis=1)
    scores["idiosyncratic_score"] = scores[[f"idiosyncratic_h{h}" for h in horizon_months]].mean(axis=1)
    return AuxiliaryScores(scores, alphas, counts, decomposition.excluded_series)


def select_auxiliary_series(
    csv_path: str | Path,
    target: str,
    *,
    train_end: str | pd.Timestamp,
    train_start: str | pd.Timestamp | None = None,
    horizons: Sequence[int] = (1, 2, 3),
    n_factors: int | None = None,
    cv_splits: int = 3,
    common_k: int = 5,
    idiosyncratic_k: int = 5,
    both_k: int = 5,
) -> AuxiliarySelection:
    """Score a vintage and select a unique set of auxiliary series.

    The both score is the lower of the common and idiosyncratic percentiles.
    Pick the both group first, then alternate common and idiosyncratic picks.
    Both requires positive scores on each measure. The idiosyncratic group
    requires a nonzero LASSO score. Fill vacancies in either group from the
    common ranking. Break ties by series name. Read the selected names from
    ``result.series`` and the groups and scores from ``result.selected``.
    """
    if any(
        isinstance(k, bool) or not isinstance(k, Integral) or k < 0
        for k in (common_k, idiosyncratic_k, both_k)
    ):
        raise ValueError("common_k, idiosyncratic_k, and both_k must be nonnegative integers.")

    result = score_auxiliary_series(
        csv_path, target, train_end=train_end, train_start=train_start,
        horizons=horizons, n_factors=n_factors, cv_splits=cv_splits,
    )
    return _select_ranked_series(result.scores, common_k, idiosyncratic_k, both_k)


def _select_ranked_series(
    scores: pd.DataFrame, common_k: int, idiosyncratic_k: int, both_k: int
) -> AuxiliarySelection:
    total = common_k + idiosyncratic_k + both_k
    if total > len(scores):
        raise ValueError(
            f"Requested {total} unique auxiliaries, but only {len(scores)} were scored. Reduce the quotas."
        )

    # Start alphabetically so stable score sorts resolve ties consistently.
    ranks = scores[["common_score", "idiosyncratic_score"]].sort_index()
    ranks["common_percentile"] = ranks["common_score"].rank(method="average", pct=True)
    ranks["idiosyncratic_percentile"] = ranks["idiosyncratic_score"].rank(method="average", pct=True)
    ranks["both_score"] = ranks[["common_percentile", "idiosyncratic_percentile"]].min(axis=1)

    positive_idiosyncratic = ranks[ranks["idiosyncratic_score"] > 0]
    both_candidates = positive_idiosyncratic[positive_idiosyncratic["common_score"] > 0]
    both_order = both_candidates.sort_values("both_score", ascending=False, kind="stable").index
    picks = dict.fromkeys(both_order[:both_k], "both")

    common_order = ranks.sort_values("common_score", ascending=False, kind="stable").index
    idiosyncratic_order = positive_idiosyncratic.sort_values(
        "idiosyncratic_score", ascending=False, kind="stable"
    ).index
    available_idiosyncratic = set(idiosyncratic_order) - picks.keys()
    idiosyncratic_left = min(idiosyncratic_k, len(available_idiosyncratic))
    common_left = total - len(picks) - idiosyncratic_left
    while common_left or idiosyncratic_left:
        if common_left:
            # Reserve the eligible series when every one is needed for the idiosyncratic quota.
            preserve_idiosyncratic = len(available_idiosyncratic) == idiosyncratic_left
            name = next(
                name for name in common_order
                if name not in picks and (not preserve_idiosyncratic or name not in available_idiosyncratic)
            )
            picks[name] = "common"
            available_idiosyncratic.discard(name)
            common_left -= 1
        if idiosyncratic_left:
            name = next(name for name in idiosyncratic_order if name in available_idiosyncratic)
            picks[name] = "idiosyncratic"
            available_idiosyncratic.remove(name)
            idiosyncratic_left -= 1

    selected = ranks.loc[list(picks)].assign(
        selection_group=pd.array(list(picks.values()), dtype="string")
    )
    return AuxiliarySelection(selected, tuple(ranks.index))


def _training_panel(
    csv_path: str | Path,
    target: str,
    train_start: str | pd.Timestamp | None,
    train_end: str | pd.Timestamp,
) -> pd.DataFrame:
    start = pd.Period(train_start, freq="M").start_time if train_start is not None else None
    end = pd.Period(train_end, freq="M").start_time
    if pd.isna(end) or (start is not None and (pd.isna(start) or start > end)):
        raise ValueError("Specify a valid training end month and a start month on or before it.")

    training_panel = load_fredmd_vintage(csv_path, through=end).loc[start:]
    if target not in training_panel.columns:
        raise ValueError(f"Target series {target!r} is missing from the CSV.")
    if len(training_panel) < 2:
        raise ValueError("The training range must contain at least two monthly observations.")
    return training_panel


def _decompose(training_panel: pd.DataFrame, target: str, n_factors: int | None) -> FactorDecomposition:
    auxiliaries = training_panel.drop(columns=target).astype(np.float64)
    missing = (~np.isfinite(auxiliaries)).sum()
    excluded = {
        name: f"{count} nonfinite training observations"
        for name, count in missing.items()
        if count > 0
    }
    auxiliaries = auxiliaries.drop(columns=list(excluded))
    constant = auxiliaries.columns[auxiliaries.nunique() == 1]
    excluded.update({name: "constant in the training period" for name in constant})
    auxiliaries = auxiliaries.drop(columns=constant)
    if auxiliaries.shape[1] < 2:
        raise ValueError("PCA requires at least two complete, nonconstant auxiliary series.")

    fit = _fit_pca(auxiliaries, n_factors)
    scores = fit.transform(auxiliaries)
    labels = [f"PC{number}" for number in range(1, scores.shape[1] + 1)]
    factors = pd.DataFrame(scores, index=auxiliaries.index, columns=labels)
    common = pd.DataFrame(
        scores @ fit.loadings, index=auxiliaries.index, columns=auxiliaries.columns
    ) * fit.scales + fit.means
    explained_variance_ratio = pd.Series(
        fit.variance_ratios, index=labels, name="explained_variance_ratio"
    )
    return FactorDecomposition(
        target=training_panel[target],
        factors=factors,
        common=common,
        idiosyncratic=auxiliaries - common,
        explained_variance_ratio=explained_variance_ratio,
        excluded_series=excluded,
    )


def _fit_pca(auxiliaries: pd.DataFrame, n_factors: int | None) -> _PCAFit:
    means = auxiliaries.mean()
    scales = auxiliaries.std(ddof=0)
    standardized = ((auxiliaries - means) / scales).to_numpy()
    _, singular_values, loadings = np.linalg.svd(standardized, full_matrices=False)
    count = _factor_count(singular_values, standardized.shape, n_factors)
    eigenvalues = singular_values**2
    return _PCAFit(means, scales, loadings[:count], eigenvalues[:count] / eigenvalues.sum())


def _factor_design(factors: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(len(factors)), factors))


def _weighted_correlation(common: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    common = common - common.mean(axis=0)
    target = target - target.mean()
    denominator = np.linalg.norm(common, axis=0) * np.linalg.norm(target)
    correlation = np.divide(
        np.abs(common.T @ target), denominator, out=np.zeros_like(weights), where=denominator > 0
    )
    return correlation * weights


def _choose_penalties(
    auxiliaries: pd.DataFrame,
    target_months: dict[int, pd.DatetimeIndex],
    future_targets: dict[int, np.ndarray],
    n_factors: int | None,
    cv_splits: int,
) -> dict[int, float]:
    from sklearn.model_selection import TimeSeriesSplit

    months = auxiliaries.index
    values = auxiliaries.to_numpy(dtype=np.float64)
    # Compare relative penalties so each fold uses the same range on its own scale.
    ratios = np.geomspace(1.0, 0.01, num=25)
    errors = {h: np.zeros(len(ratios)) for h in future_targets}
    validated = dict.fromkeys(future_targets, 0)
    splits = TimeSeriesSplit(n_splits=cv_splits)
    for train_rows, validation_rows in splits.split(auxiliaries):
        cutoff, validation_end = months[train_rows[-1]], months[validation_rows[-1]]
        prefix = auxiliaries.iloc[train_rows]
        pca_inputs = prefix.loc[:, prefix.nunique() > 1]
        if pca_inputs.shape[1] < 2:
            continue
        pca = _fit_pca(pca_inputs, n_factors)
        design = _factor_design(pca.transform(auxiliaries))

        for horizon, future in future_targets.items():
            observed = np.isfinite(future)
            # Fit only on pairs whose future response is observed by the cutoff.
            train = observed & (target_months[horizon] <= cutoff)
            validation = observed & (months >= cutoff) & (target_months[horizon] <= validation_end)
            if train.sum() <= design.shape[1] or not validation.any():
                continue
            fit = _fit_lasso(values[train], design[train], future[train], ratios)
            errors[horizon] += fit.validation_errors(values[validation], design[validation], future[validation])
            validated[horizon] += int(validation.sum())

    missing = [h for h, count in validated.items() if count == 0]
    if missing:
        raise ValueError(f"Too few training pairs to tune LASSO at horizons {missing}. Use a longer training range.")
    return {h: float(ratios[np.argmin(error)]) for h, error in errors.items()}


def _fit_lasso(
    values: np.ndarray, factors: np.ndarray, target: np.ndarray, ratios: np.ndarray, *, max_iter: int = 10000
) -> _LassoFit:
    from sklearn.linear_model import lasso_path

    observed = np.column_stack((values, target))
    weights = np.linalg.lstsq(factors, observed, rcond=None)[0]
    residuals = observed - factors @ weights
    scales = residuals.std(axis=0)
    # Roundoff from a perfectly explained component is not a predictive signal.
    active = scales > np.sqrt(np.finfo(np.float64).eps) * observed.std(axis=0)
    predictor_scales = np.where(active[:-1], scales[:-1], 1.0)
    coefficients = np.zeros((values.shape[1], len(ratios)))
    alphas = np.zeros(len(ratios))

    if active[-1] and active[:-1].any():
        predictors = (residuals[:, :-1] / predictor_scales)[:, active[:-1]]
        response = residuals[:, -1] / scales[-1]
        alpha_max = np.abs(predictors.T @ response).max() / len(response)
        if alpha_max > np.finfo(np.float64).eps:
            alphas, coefficients[active[:-1]], _ = lasso_path(
                predictors, response, alphas=alpha_max * ratios, max_iter=max_iter
            )

    return _LassoFit(coefficients, alphas, weights, predictor_scales, float(scales[-1]))


def load_fredmd_vintage(csv_path: str | Path, *, through: str | pd.Timestamp) -> pd.DataFrame:
    """Read and transform one monthly vintage through an inclusive cutoff month."""
    end = pd.Period(through, freq="M").start_time
    if pd.isna(end):
        raise ValueError("Specify a valid end month for the vintage.")
    frame = pd.read_csv(Path(csv_path), na_values=["."])
    if frame.empty or frame.shape[1] < 2:
        raise ValueError("Expected a monthly CSV with a date column and series columns.")
    frame.columns = frame.columns.str.strip()
    if not frame.columns.is_unique:
        raise ValueError("CSV column names must be distinct.")

    date_column = frame.columns[0]
    marker = str(frame.iloc[0, 0]).strip().lower().rstrip(":")
    codes = None
    if marker in {"transform", "transformation", "tcode"}:
        codes = pd.to_numeric(frame.iloc[0].drop(date_column), errors="coerce")
        invalid = codes.index[~codes.isin(_TRANSFORMATION_LAGS)].tolist()
        if invalid:
            raise ValueError(f"Expected FRED-MD transformation codes 1–7 for {', '.join(invalid)}.")
        frame = frame.iloc[1:]

    # Pandas 2 added the mixed-format parser. Pandas 1 already infers each date.
    date_format = "mixed" if int(pd.__version__.split(".", 1)[0]) >= 2 else None
    dates = pd.to_datetime(frame.pop(date_column).astype("string"), format=date_format)
    frame.index = pd.DatetimeIndex(dates, name="date").to_period("M").to_timestamp()
    if frame.index.hasnans or not frame.index.is_unique:
        raise ValueError("The first column must contain one valid date per month.")
    values = frame.sort_index().loc[:end].apply(pd.to_numeric).asfreq("MS")
    values = values.replace([np.inf, -np.inf], np.nan)
    if codes is None:
        return values

    transformed = pd.DataFrame(
        {name: _transform(values[name], int(code)) for name, code in codes.items()},
        index=values.index,
    )
    warmup = max(_TRANSFORMATION_LAGS[int(code)] for code in codes)
    return transformed.iloc[warmup:].replace([np.inf, -np.inf], np.nan)


def _transform(values: pd.Series, code: int) -> pd.Series:
    """Apply one of the seven FRED-MD transformation codes."""
    if code == 7:
        return values.pct_change(fill_method=None).diff()
    if code in {4, 5, 6}:
        values = np.log(values.where(values > 0))
    for _ in range(_TRANSFORMATION_LAGS[code]):
        values = values.diff()
    return values


def _factor_count(
    singular_values: np.ndarray, shape: tuple[int, int], n_factors: int | None
) -> int:
    """Choose the largest eigenvalue gap by ratio among leading components."""
    tolerance = singular_values[0] * max(shape) * np.finfo(np.float64).eps
    rank = int(np.count_nonzero(singular_values > tolerance))
    if n_factors is not None:
        maximum = min(rank, shape[1] - 1)
        if (
            isinstance(n_factors, bool)
            or not isinstance(n_factors, Integral)
            or not 1 <= n_factors <= maximum
        ):
            raise ValueError(f"n_factors must be an integer between 1 and {maximum}.")
        return int(n_factors)

    # Search the leading half and skip ratios with numerically zero denominators.
    candidates = min(len(singular_values) // 2, rank - 1)
    if candidates == 0:
        return 1
    ratios = (singular_values[:candidates] / singular_values[1:candidates + 1])**2
    return int(np.argmax(ratios)) + 1
