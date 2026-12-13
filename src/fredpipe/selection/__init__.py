"""Selection step (SPEC.md §3.2–3.4).

Importing this package auto-imports every module in ``selection/`` and ``selection/baselines/``
(and every sub-package such as ``selection/dtw/``), so each selector registers itself.
To add a selector, drop one file into ``selection/``; no shared code changes.
"""

from __future__ import annotations

import importlib
import pkgutil

from fredpipe.selection.base import (
    BaseSelector,
    SelectionInput,
    SelectionResult,
    make_selection_input,
    ranking_from_scores,
)
from fredpipe.selection.registry import get_selector, list_selectors, register_selector

__all__ = [
    "BaseSelector",
    "SelectionInput",
    "SelectionResult",
    "get_selector",
    "list_selectors",
    "make_selection_input",
    "ranking_from_scores",
    "register_selector",
]

# Shared helpers in selection/ that are not selectors; skipped by the auto-import.
_NOT_SELECTORS = {"base", "registry", "cutoff", "cache", "group_report"}


def _auto_import() -> None:
    for pkg_name in (__name__, f"{__name__}.baselines"):
        pkg = importlib.import_module(pkg_name)
        for info in pkgutil.iter_modules(pkg.__path__):
            if info.name.startswith("_") or info.name in _NOT_SELECTORS or info.name == "baselines":
                continue
            importlib.import_module(f"{pkg_name}.{info.name}")


_auto_import()
