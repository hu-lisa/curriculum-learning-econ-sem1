"""Shared cutoff for RANKING outputs only (F14; SPEC.md §3.2).

``subset`` and ``derived`` outputs are used as-is and never pass through here.
"""

from __future__ import annotations

import warnings

from fredpipe.config import CutoffConfig
from fredpipe.selection.base import SelectionResult


def apply_cutoff(
    result: SelectionResult, cutoff: CutoffConfig, k: int | str | None = None
) -> list[str] | None:
    """Return the kept series (best first) for one run, or ``None`` if the run must be skipped.

    - ``top_k``: ``k=0`` → ``[]`` (target alone); ``k="all"`` → the whole ranking; a ``k``
      longer than the ranking → ``None`` with a warning.
    - ``score_threshold``: series whose score beats ``cutoff.value`` (strictly), in rank order.
      Needs ``scores`` and ``higher_is_better``.
    - ``module_default``: the ranking exactly as the module returned it.
    """
    if result.kind != "ranking":
        raise ValueError(f"cutoffs apply to rankings only; got kind={result.kind!r}")
    ranking = list(result.selected)
    if cutoff.type == "top_k":
        if k == "all":
            return ranking
        if not isinstance(k, int) or k < 0:
            raise ValueError(f"top_k needs an integer k >= 0 or 'all', got {k!r}")
        if k > len(ranking):
            warnings.warn(
                f"k={k} is longer than the ranking ({len(ranking)} series); run skipped",
                stacklevel=2,
            )
            return None
        return ranking[:k]
    if cutoff.type == "score_threshold":
        if result.scores is None or result.higher_is_better is None:
            raise ValueError("score_threshold needs a ranking with scores and higher_is_better")
        v = float(cutoff.value)  # type: ignore[arg-type]
        s = result.scores
        keep = {m for m in s.index if (s[m] > v if result.higher_is_better else s[m] < v)}
        return [m for m in ranking if m in keep]
    if cutoff.type == "module_default":
        return ranking
    raise ValueError(f"unknown cutoff type {cutoff.type!r}")
