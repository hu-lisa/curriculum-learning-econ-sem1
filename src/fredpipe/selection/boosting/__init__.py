"""Paper-based boosting selector; implementation and diagnostics are self-contained."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.selection.base import (
    BaseSelector,
    SelectionInput,
    SelectionResult,
    ranking_from_scores,
)
from fredpipe.selection.boosting.core import fit_path, lagged_design, select_steps
from fredpipe.selection.registry import register_selector


@register_selector("boosting")
class BoostingSelector(BaseSelector):
    """Rank series by their summed in-training SSE reductions across all selected lags.

    Paper's linear forecaster is retained as fitted state for a separate reference
    forecast. The ranking feeds the shared neural forecaster: an explicit adaptation,
    not a claim to reproduce the paper's full empirical experiment.
    """

    output_kind = "ranking"
    views = ("transformed",)
    default_params = {"lags": 12, "learning_rate": 0.1, "max_steps": 200, "cv_folds": 3}

    def select(self, inp: SelectionInput) -> SelectionResult:
        p = self.params
        if not isinstance(p["max_steps"], int) or p["max_steps"] < 1:
            raise ValueError("max_steps must be an integer >=1")
        # Defend the boundary even when called outside make_selection_input().
        train = inp.transformed.loc[inp.train_start : inp.train_end]
        x, y, features = lagged_design(train, inp.target, inp.candidates, p["lags"])
        xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
        steps, curve, folds = select_steps(
            xv,
            yv,
            max_steps=p["max_steps"],
            learning_rate=p["learning_rate"],
            cv_folds=p["cv_folds"],
        )
        fit, _ = fit_path(xv, yv, steps=steps, learning_rate=p["learning_rate"])
        self.fit_, self.features_, self.cv_curve_ = fit, features, curve
        scores = pd.Series(0.0, index=sorted(inp.candidates), dtype=float)
        for j, (series, _) in enumerate(features):
            if series != inp.target:
                scores.loc[series] += float(fit.gains[j])
        self.feature_table_ = pd.DataFrame(
            [
                {
                    "series": c,
                    "lag": lag,
                    "is_target_history": c == inp.target,
                    "coefficient_standardized": float(fit.coefficients[j]),
                    "coefficient_original": float(fit.coefficients[j] / fit.scale[j]),
                    "sse_reduction": float(fit.gains[j]),
                    "updates": int(fit.update_counts[j]),
                }
                for j, (c, lag) in enumerate(features)
            ]
        )
        self.update_table_ = pd.DataFrame(
            [
                {**row, "series": features[row["feature"]][0], "lag": features[row["feature"]][1]}
                for row in fit.path
            ]
        )
        for fold in folds:
            fold["train_last_month"] = str(y.index[fold["train_rows"] - 1])
            fold["validation_first_month"] = str(y.index[fold["validation_start_row"]])
            fold["validation_last_month"] = str(y.index[fold["validation_end_row"]])
        return SelectionResult(
            kind="ranking",
            selected=ranking_from_scores(scores, higher_is_better=True),
            scores=scores,
            higher_is_better=True,
            diagnostics={
                "paper": "Buchen and Wohlrabe (2011), doi:10.1016/j.econlet.2011.05.040",
                "selected_steps": steps,
                "stopping_at_search_boundary": steps == p["max_steps"],
                "n_training_responses": len(y),
                "n_lag_features": len(features),
                "first_training_response": str(y.index[0]),
                "last_training_response": str(y.index[-1]),
                "n_active_auxiliary_series": int((scores > 0).sum()),
                "zero_score_series": list(scores.index[scores == 0]),
                "target_history_sse_reduction": float(
                    sum(fit.gains[j] for j, (c, _) in enumerate(features) if c == inp.target)
                ),
                "score_definition": "sum of training SSE reductions over a series' selected lags",
                "cv_folds": folds,
                "cv_curve": curve,
                "adaptation": "series ranking for shared neural forecasts; training-only chronological CV",
            },
        )

    def save_artifacts(self, inp, result, out_dir: Path) -> None:
        """Save from an independently fitted copy so cached rankings keep full artifacts."""
        if not hasattr(self, "fit_"):
            self.select(inp)
        self.feature_table_.to_csv(out_dir / "lag_coefficients.csv", index=False)
        self.update_table_.to_csv(out_dir / "boosting_updates.csv", index=False)
        pd.DataFrame(self.cv_curve_).to_csv(out_dir / "internal_cv.csv", index=False)
        np.savez(
            out_dir / "linear_boost_fit.npz",
            mean=self.fit_.mean,
            scale=self.fit_.scale,
            coefficients=self.fit_.coefficients,
            intercept=self.fit_.intercept,
        )
        (out_dir / "feature_order.json").write_text(json.dumps(self.features_))
