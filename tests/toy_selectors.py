"""Tiny selectors used only by the tests. Registered when tests/conftest.py imports this module.

- ``toy_rank``: ranking by training-period variance (deterministic).
- ``toy_random``: stochastic ranking with ``n_draws`` (exercises draw expansion).
- ``example_pc1``: DERIVED example: first principal component of the standardised candidates,
  fitted on training months only; ``transform()`` applies the fitted loadings month by month.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fredpipe.selection import BaseSelector, SelectionInput, SelectionResult, register_selector
from fredpipe.selection.base import ranking_from_scores


@register_selector("toy_rank")
class ToyRankSelector(BaseSelector):
    """Rank candidates by training variance of the transformed view (highest first)."""

    output_kind = "ranking"
    default_params = {"reverse": False}

    def select(self, inp: SelectionInput) -> SelectionResult:
        var = inp.transformed[inp.candidates].var().fillna(0.0)
        return SelectionResult(
            kind="ranking",
            selected=ranking_from_scores(var, higher_is_better=not self.params["reverse"]),
            scores=var,
            higher_is_better=not self.params["reverse"],
        )


@register_selector("toy_random")
class ToyRandomSelector(BaseSelector):
    """Random permutation; one draw per seed."""

    output_kind = "ranking"
    default_params = {"n_draws": 3}

    def select(self, inp: SelectionInput) -> SelectionResult:
        rng = np.random.default_rng(inp.seed)
        return SelectionResult(kind="ranking", selected=list(rng.permutation(inp.candidates)))


@register_selector("example_pc1")
class ExamplePC1Selector(BaseSelector):
    """First principal component of the candidates (transformed view), fitted on training months."""

    output_kind = "derived"
    default_params = {"column": "PC1_EXAMPLE"}

    def select(self, inp: SelectionInput) -> SelectionResult:
        x = inp.transformed[inp.candidates]
        self.mean_ = x.mean()
        self.sd_ = x.std().replace(0.0, 1.0).fillna(1.0)
        z = ((x - self.mean_) / self.sd_).fillna(0.0).to_numpy()
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        load = vt[0]
        load = load if load.sum() >= 0 else -load  # fix the sign so output is deterministic
        self.loadings_ = pd.Series(load, index=inp.candidates)
        share = float(s[0] ** 2 / (s**2).sum())
        return SelectionResult(
            kind="derived", selected=[self.params["column"]], diagnostics={"explained_share": share}
        )

    def transform(self, levels: pd.DataFrame, transformed: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.loadings_.index)
        z = ((transformed[cols] - self.mean_) / self.sd_).fillna(0.0)
        return pd.DataFrame(
            {self.params["column"]: z.to_numpy() @ self.loadings_.to_numpy()},
            index=transformed.index,
        )
