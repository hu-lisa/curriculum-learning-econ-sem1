"""Baseline ``same_group``: every candidate in the target's FRED-MD group (subset)."""

from __future__ import annotations

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector


@register_selector("same_group")
class SameGroupSelector(BaseSelector):
    """Train with the candidates that share the target's group (empty if the group is unknown)."""

    output_kind = "subset"

    def select(self, inp: SelectionInput) -> SelectionResult:
        groups = inp.metadata["group_id"]
        g = int(groups.get(inp.target, 0))
        if g == 0:
            return SelectionResult(
                kind="subset", selected=[], diagnostics={"note": "target group unknown"}
            )
        chosen = [c for c in inp.candidates if int(groups.get(c, 0)) == g]
        return SelectionResult(kind="subset", selected=chosen, diagnostics={"group_id": g})
