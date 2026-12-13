"""Baseline ``random_k``: a random permutation of the candidates (ranking).

Each draw uses ``seed = draw`` (the pipeline runs draws ``0..n_draws-1``), so top-k of draw d
is a uniformly random k-subset; across draws the report shows a random-k band.
"""

from __future__ import annotations

import numpy as np

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector


@register_selector("random_k")
class RandomKSelector(BaseSelector):
    """Random ranking; one selection seed per draw."""

    output_kind = "ranking"
    default_params = {"n_draws": 20}

    def select(self, inp: SelectionInput) -> SelectionResult:
        rng = np.random.default_rng(inp.seed)
        order = rng.permutation(len(inp.candidates))
        return SelectionResult(
            kind="ranking",
            selected=[inp.candidates[i] for i in order],
            diagnostics={"selection_seed": inp.seed},
        )

    def cache_key_params(self) -> dict:
        # n_draws only says how many draws to run; it does not change a single draw's output
        return {}
