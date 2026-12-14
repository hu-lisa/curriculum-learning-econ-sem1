"""Small statistics shared by the experiment analyses: permutation p-values and Holm's step-down."""

from __future__ import annotations

import numpy as np


def permutation_p(observed: float, null: np.ndarray, *, larger_is_extreme: bool = True) -> float:
    """One-sided permutation p-value with the +1 correction: ``(1 + #extreme) / (n + 1)``.

    ``#extreme`` counts null values at least as extreme as ``observed`` (``>=`` when larger is
    extreme, ``<=`` otherwise). NaN null values are ignored; NaN observed gives NaN.
    """
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or len(null) == 0:
        return float("nan")
    hits = (null >= observed) if larger_is_extreme else (null <= observed)
    return float((1 + int(hits.sum())) / (len(null) + 1))


def holm(pvalues) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values, in the input order.

    Sort the m p-values ascending; the i-th smallest (i = 1..m) gets ``(m - i + 1) * p``, made
    non-decreasing along the sorted order and capped at 1. NaN entries stay NaN and do not count
    towards m.
    """
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    if m == 0:
        return out
    order = ok[np.argsort(p[ok], kind="stable")]
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out[order] = adj
    return out
