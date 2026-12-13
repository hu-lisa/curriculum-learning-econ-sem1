"""Baseline ``correlation``: rank candidates by Pearson correlation with the target (ranking)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fredpipe.data.transform import get_view
from fredpipe.selection.base import (
    BaseSelector,
    SelectionInput,
    SelectionResult,
    ranking_from_scores,
)
from fredpipe.selection.registry import register_selector

MIN_OVERLAP = 12


@register_selector("correlation")
class CorrelationSelector(BaseSelector):
    """Pearson correlation with the target over training months (pairwise-complete).

    ``absolute: true`` ranks by |rho|. Candidates with fewer than 12 overlapping months or zero
    variance get score 0 and are flagged in diagnostics.
    """

    output_kind = "ranking"
    views = ("transformed", "levels")
    default_params = {"view": "transformed", "absolute": True}

    def select(self, inp: SelectionInput) -> SelectionResult:
        df = get_view(self.params["view"], inp.levels, inp.transformed, inp.metadata["tcode"])
        y = df[inp.target]
        scores, flagged = {}, []
        for c in inp.candidates:
            pair = pd.concat([y, df[c]], axis=1).dropna()
            if len(pair) < MIN_OVERLAP or pair.iloc[:, 0].std() == 0 or pair.iloc[:, 1].std() == 0:
                scores[c] = 0.0
                flagged.append(c)
                continue
            rho = float(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1])
            scores[c] = abs(rho) if self.params["absolute"] else rho
        s = pd.Series(scores, dtype=float)
        return SelectionResult(
            kind="ranking",
            selected=ranking_from_scores(s, higher_is_better=True),
            scores=s,
            higher_is_better=True,
            diagnostics={"flagged_zero_score": flagged},
        )
