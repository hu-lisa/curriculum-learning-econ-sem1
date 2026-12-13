"""Two selectors sharing one frozen training-only feature recipe."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector

from .geometry import audit, farthest_first, nearest, training_map


def diagnostics(m, inp):
    return {
        "recipe": "instance_space_pilot_v1",
        "block_start": m.block[0],
        "block_end": m.block[1],
        "block_months": m.block[2],
        "dropped_constant_features": m.scaling.index[~m.scaling.retained].tolist(),
        "feature_flags": m.flags,
        "explained_variance_ratio": m.variance.explained_variance_ratio.tolist(),
        "projection_audit": audit(m, inp.target),
        "versions": {
            p: version(p) for p in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn")
        },
    }


class _InstanceSelector(BaseSelector):
    output_kind = "ranking"
    default_params = {}  # no tunable recipe parameters in this pilot
    views = ("transformed",)

    def save_artifacts(self, inp: SelectionInput, result: SelectionResult, out_dir: Path) -> None:
        from .plotting import write_artifacts

        m = training_map(inp)  # also works when shared runner restores only cached ranking
        expected = (
            nearest(m.distances, inp.target)
            if self.name == "instance_near"
            else farthest_first(m.distances, inp.target)[0]
        )
        if expected != result.selected:
            raise ValueError(
                "cached instance ranking differs from current map; investigate versions/cache"
            )
        write_artifacts(m, inp, result, out_dir)


@register_selector("instance_near")
class InstanceNear(_InstanceSelector):
    def select(self, inp: SelectionInput) -> SelectionResult:
        m = training_map(inp)
        order = nearest(m.distances, inp.target)
        return SelectionResult(
            kind="ranking",
            selected=order,
            scores=m.distances.loc[order, inp.target].copy(),
            higher_is_better=False,
            diagnostics=diagnostics(m, inp),
        )


@register_selector("instance_coverage")
class InstanceCoverage(_InstanceSelector):
    def select(self, inp: SelectionInput) -> SelectionResult:
        m = training_map(inp)
        order, marginal = farthest_first(m.distances, inp.target)
        diag = diagnostics(m, inp)
        diag["marginal_distances"] = marginal
        return SelectionResult(kind="ranking", selected=order, scores=None, diagnostics=diag)
