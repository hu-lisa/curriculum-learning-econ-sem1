"""Dynamic time warping: the dynamic program (SPEC.md §3.4, F25, F26).

    γ(i, j) = d(i, j) + min(γ(i−1, j−1), γ(i−1, j), γ(i, j−1)),   restricted to |i − j| ≤ window

(a Sakoe–Chiba band; ``window=None`` = unconstrained). Normalisation:

- ``n_plus_m``: Γ = γ(N, M) / (N + M)  (Franses & Wiemann 2020)
- ``path_length``: Γ = γ(N, M) / K, with K the number of matched pairs on the optimal path.

The NumPy version fills the matrix one anti-diagonal at a time (every cell on an anti-diagonal
depends only on the two previous ones, so each diagonal is one vectorised step). If ``numba`` is
installed, a compiled row-by-row loop is used instead; both give identical results.
Set the environment variable ``FREDPIPE_NO_NUMBA=1`` to force the NumPy version.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

try:  # optional speed-up
    if os.environ.get("FREDPIPE_NO_NUMBA"):
        raise ImportError
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_NUMBA = False

NORMALIZATIONS = ("n_plus_m", "path_length")
POINT_METRICS = ("abs", "squared")


@dataclass(frozen=True)
class DTWResult:
    """Outcome of one DTW comparison. ``path`` holds 0-based (i, j) pairs from (0, 0) to (N−1, M−1)."""

    distance: float  # normalised cost Γ
    cost: float  # γ(N, M)
    path: np.ndarray | None  # shape (K, 2), int
    n: int
    m: int

    @property
    def path_length(self) -> int | None:
        return None if self.path is None else int(len(self.path))


def pointwise_cost(x: np.ndarray, y: np.ndarray, metric: str = "abs") -> np.ndarray:
    """N×M matrix of point distances ``|x_i − y_j|`` (abs) or ``(x_i − y_j)²`` (squared)."""
    diff = np.asarray(x, dtype=float)[:, None] - np.asarray(y, dtype=float)[None, :]
    if metric == "abs":
        return np.abs(diff)
    if metric == "squared":
        return diff * diff
    raise ValueError(f"unknown point metric {metric!r}; use one of {POINT_METRICS}")


def accumulate_numpy(cost: np.ndarray, window: int | None = None) -> np.ndarray:
    """Accumulated cost matrix D of shape (N+1, M+1) (D[0, 0] = 0, borders = inf), NumPy version."""
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for d in range(2, n + m + 1):  # d = i + j (1-based)
        lo, hi = max(1, d - m), min(n, d - 1)
        if window is not None:
            lo = max(lo, -((window - d) // 2))  # ceil((d − w) / 2)
            hi = min(hi, (d + window) // 2)
        if lo > hi:
            continue
        i = np.arange(lo, hi + 1)
        j = d - i
        D[i, j] = cost[i - 1, j - 1] + np.minimum(
            np.minimum(D[i - 1, j - 1], D[i - 1, j]), D[i, j - 1]
        )
    return D


if HAVE_NUMBA:

    @njit(cache=True)
    def _accumulate_numba(cost: np.ndarray, window: int) -> np.ndarray:  # pragma: no cover - jit
        n, m = cost.shape
        D = np.full((n + 1, m + 1), np.inf)
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            jlo, jhi = 1, m
            if window >= 0:
                jlo = max(1, i - window)
                jhi = min(m, i + window)
            for j in range(jlo, jhi + 1):
                best = D[i - 1, j - 1]
                if D[i - 1, j] < best:
                    best = D[i - 1, j]
                if D[i, j - 1] < best:
                    best = D[i, j - 1]
                D[i, j] = cost[i - 1, j - 1] + best
        return D


def accumulate(
    cost: np.ndarray, window: int | None = None, use_numba: bool | None = None
) -> np.ndarray:
    """Accumulated cost matrix; uses numba when available (``use_numba=None``)."""
    cost = np.ascontiguousarray(cost, dtype=float)
    if use_numba is None:
        use_numba = HAVE_NUMBA
    if use_numba:
        if not HAVE_NUMBA:
            raise RuntimeError("numba is not installed")
        return _accumulate_numba(cost, -1 if window is None else int(window))
    return accumulate_numpy(cost, window)


def backtrack(D: np.ndarray) -> np.ndarray:
    """Optimal warping path from an accumulated matrix; ties prefer the diagonal step."""
    i, j = D.shape[0] - 1, D.shape[1] - 1
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        if i == 1:
            j -= 1
        elif j == 1:
            i -= 1
        else:
            diag, up, left = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
            if diag <= up and diag <= left:
                i, j = i - 1, j - 1
            elif up <= left:
                i -= 1
            else:
                j -= 1
        path.append((i - 1, j - 1))
    return np.asarray(path[::-1], dtype=int)


def dtw_from_cost(
    cost: np.ndarray,
    window: int | None = None,
    normalize: str = "n_plus_m",
    return_path: bool = False,
    use_numba: bool | None = None,
) -> DTWResult:
    """Run the DP on a precomputed N×M cost matrix.

    Raises ``ValueError`` if the band is narrower than ``|N − M|`` (no admissible path).
    """
    if normalize not in NORMALIZATIONS:
        raise ValueError(f"unknown normalisation {normalize!r}; use one of {NORMALIZATIONS}")
    n, m = cost.shape
    if n == 0 or m == 0:
        raise ValueError("DTW needs two non-empty series")
    if window is not None:
        if window < 0:
            raise ValueError("window must be >= 0 or None")
        if window < abs(n - m):
            raise ValueError(
                f"window={window} is narrower than |N - M| = {abs(n - m)}: no path exists"
            )
    D = accumulate(cost, window, use_numba)
    total = float(D[n, m])
    path = backtrack(D) if (return_path or normalize == "path_length") else None
    denom = (n + m) if normalize == "n_plus_m" else len(path)  # type: ignore[arg-type]
    return DTWResult(
        distance=total / denom, cost=total, path=path if return_path else None, n=n, m=m
    )


def dtw(
    x: np.ndarray,
    y: np.ndarray,
    metric: str = "abs",
    window: int | None = None,
    normalize: str = "n_plus_m",
    return_path: bool = False,
    use_numba: bool | None = None,
) -> DTWResult:
    """DTW between two 1-D series with an ``abs`` or ``squared`` point distance."""
    return dtw_from_cost(pointwise_cost(x, y, metric), window, normalize, return_path, use_numba)


def average_signed_lag(path: np.ndarray) -> float:
    """Mean of ``i − j`` along the path, where ``i`` indexes the target and ``j`` the candidate.

    Positive means the candidate **leads**: the candidate's point j is matched with a later
    target point i (the candidate moved first).
    """
    return float(np.mean(path[:, 0] - path[:, 1]))
