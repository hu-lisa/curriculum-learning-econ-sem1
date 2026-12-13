"""Baseline ``all``: every candidate (subset)."""

from __future__ import annotations

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector


@register_selector("all")
class AllSelector(BaseSelector):
    """Train with every candidate series."""

    output_kind = "subset"

    def select(self, inp: SelectionInput) -> SelectionResult:
        return SelectionResult(kind="subset", selected=list(inp.candidates))
