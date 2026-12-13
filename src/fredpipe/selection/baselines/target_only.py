"""Baseline ``target_only``: no extra series (subset, ``selected=[]``)."""

from __future__ import annotations

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector


@register_selector("target_only")
class TargetOnlySelector(BaseSelector):
    """Train on the target alone."""

    output_kind = "subset"

    def select(self, inp: SelectionInput) -> SelectionResult:
        return SelectionResult(kind="subset", selected=[])
