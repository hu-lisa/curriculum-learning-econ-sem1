"""Rank auxiliaries by the effect of sharing their AR slopes with the target."""

from __future__ import annotations

from math import isfinite
from numbers import Real
from pathlib import Path

import pandas as pd

from fredpipe.selection.base import (
    BaseSelector,
    SelectionInput,
    SelectionResult,
    ranking_from_scores,
)
from fredpipe.selection.registry import register_selector

from .score import score_candidates
from .windows import transform_training_levels

_COMMON_PARAMS = {
    "lags": 12,
    "n_blocks": 4,
    "block_months": 60,
    "min_fit_rows": 120,
    "outliers": "iqr10",
    "ridge_strength": 0.5,
}


def _validate_params(params: dict) -> None:
    for key in ("lags", "n_blocks", "block_months", "min_fit_rows"):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if params["min_fit_rows"] <= params["lags"]:
        raise ValueError("min_fit_rows must be greater than lags")
    if params["outliers"] not in ("iqr10", "none"):
        raise ValueError("outliers must be iqr10 or none")
    for key in ("ridge_strength", "pooling_strength"):
        if key in params:
            value = params[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{key} must be a finite nonnegative number")


class _ARSelector(BaseSelector):
    output_kind = "ranking"
    views = ("levels",)

    def __init__(self, **params) -> None:
        super().__init__(**params)
        _validate_params(self.params)

    def select(self, inp: SelectionInput) -> SelectionResult:
        raw = transform_training_levels(inp)
        params = {"pooling_strength": None, **self.params}
        diagnostics = score_candidates(raw, inp.target, **params)
        scores = pd.Series(
            {name: row["gain_pct"] for name, row in diagnostics["candidates"].items()},
            dtype=float,
        )
        return SelectionResult(
            kind="ranking",
            selected=ranking_from_scores(scores, higher_is_better=True),
            scores=scores,
            higher_is_better=True,
            diagnostics=diagnostics,
        )

    def save_artifacts(self, inp: SelectionInput, result: SelectionResult, out_dir: Path) -> None:
        out_dir.mkdir(exist_ok=True, parents=True)
        scores, folds = [], []
        diagnostics = result.diagnostics
        for rank, name in enumerate(result.selected, start=1):
            entry = diagnostics["candidates"][name]
            scores.append(
                {
                    "rank": rank,
                    "mnemonic": name,
                    "gain_pct": entry["gain_pct"],
                    "mae": entry["mae"],
                    "mse": entry["mse"],
                    "gain_vs_ridge_pct": entry["gain_vs_ridge_pct"],
                    "blocks_helped": entry["blocks_helped"],
                    "group_name": inp.metadata.at[name, "group_name"],
                    "autocorr_lag1": inp.transformed[name].autocorr(),
                }
            )
            folds.extend({"mnemonic": name, **fold} for fold in entry["folds"])
        columns = [
            "rank",
            "mnemonic",
            "gain_pct",
            "mae",
            "mse",
            "gain_vs_ridge_pct",
            "blocks_helped",
            "group_name",
            "autocorr_lag1",
        ]
        pd.DataFrame(scores, columns=columns).to_csv(out_dir / "candidate_scores.csv", index=False)
        pd.DataFrame(
            folds, columns=["mnemonic", "fit_end", "n_aux_fit", "mae", "mse", "gain_pct"]
        ).to_csv(out_dir / "candidate_folds.csv", index=False)
        pd.json_normalize(diagnostics["folds"], sep="_").to_csv(
            out_dir / "target_folds.csv", index=False
        )
        pd.DataFrame(
            [{"mnemonic": name, **reason} for name, reason in diagnostics["excluded"].items()],
            columns=["mnemonic", "fit_end", "reason"],
        ).to_csv(out_dir / "excluded.csv", index=False)


@register_selector("ar_sharing")
class ARSharingSelector(_ARSelector):
    """Partially pool each candidate's AR slopes with the target's slopes."""

    default_params = {**_COMMON_PARAMS, "pooling_strength": 0.5}


@register_selector("ar_shared_slopes")
class ARSharedSlopesSelector(_ARSelector):
    """Share one slope vector per pair and keep each series' intercept."""

    default_params = dict(_COMMON_PARAMS)
