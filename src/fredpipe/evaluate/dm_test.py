"""Diebold–Mariano test with the Harvey–Leybourne–Newbold small-sample correction (F44).

Loss differential d_t = L(e1_t) − L(e2_t) with L = squared error (power 2) or absolute (power 1).
DM = d̄ / sqrt(V̂(d̄)), V̂(d̄) = (γ̂₀ + 2 Σ_{k=1}^{h−1} γ̂_k) / T.
HLN = DM · sqrt((T + 1 − 2h + h(h − 1)/T) / T), compared with Student t(T − 1), two-sided.

A negative statistic means forecast 1 has the lower loss.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 2) -> tuple[float, float]:
    """Return ``(hln_statistic, two_sided_p_value)`` comparing forecast errors ``e1`` vs ``e2``."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    if e1.shape != e2.shape or e1.ndim != 1:
        raise ValueError("e1 and e2 must be 1-D arrays of the same length")
    d = np.abs(e1) ** power - np.abs(e2) ** power
    T = len(d)
    if T < 3:
        return float("nan"), float("nan")
    dbar = d.mean()
    dc = d - dbar
    gamma = [float(dc @ dc) / T] + [float(dc[k:] @ dc[:-k]) / T for k in range(1, h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / T
    if var <= 0:
        return float("nan"), float("nan")
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(hln), df=T - 1)
    return float(hln), float(p)
