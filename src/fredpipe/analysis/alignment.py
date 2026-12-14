"""DTW experiment v1, Q1: do DTW-close series share a FRED-MD group? (docs/experiments/dtw-v1.md)

Design rows A1, A4, B8, E1–E7. No training and no test months: every number here comes from
training months only (A4), through :func:`fredpipe.selection.base.make_selection_input`.

1. **Matrices (E1, E5).** Every series that survives cleaning is made the target in turn, and
   the existing selectors score it against all the others: the DTW selector with the
   experiment's ``dtw`` params (distance), and the correlation selector on the transformed view
   (distance ``1 - |rho|``). DTW is symmetric in exact arithmetic; the matrix is checked for it
   and the two directions are averaged.
2. **Statistics (E2), each with a permutation test (E3)** that shuffles the labels (group sizes
   kept) and reports the observed value, the permutation mean and a one-sided p-value:

   (a) own-group enrichment: share of a series' k nearest that are in its own group (mean over
       series, and per group); larger is more aligned;
   (b) within/between ratio: mean within-group distance / mean between-group distance over all
       pairs; smaller is more aligned;
   (c) nearest-neighbour agreement: share of series whose nearest series is in its own group.
3. **Where it differs (E6):** a group-by-group table of nearest neighbours and the list of
   cross-group nearest pairs with DTW's average lead/lag.
4. **Explanations (E7):** (i) the same statistics with trend-type labels from the tcode;
   (ii) cross-group nearest pairs that involve a leading or coincident indicator vs the share
   expected for random pairs.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fredpipe.analysis.stats import permutation_p
from fredpipe.selection.base import BaseSelector, SelectionInput

log = logging.getLogger("fredpipe.analysis.alignment")

# E7(i): trend type implied by the FRED-MD tcode.
TREND_TYPE = {
    1: "levels",
    2: "first difference",
    5: "first difference",
    3: "second difference",
    6: "second difference",
    4: "other",
    7: "other",
}
SYMMETRY_RTOL = 1e-9
SYMMETRY_ATOL = 1e-12
PERM_BATCH = 500


@dataclass
class PairwiseMatrix:
    """A symmetric distance matrix over ``series`` (vintage order), from one selector.

    ``raw`` is as computed (row = the series used as target, column = candidate); ``distance``
    is ``(raw + raw.T) / 2``. ``lag`` (DTW only) is the average signed lag along the warping
    path, row = target, column = candidate, positive = the column series leads the row series.
    """

    distance: pd.DataFrame
    raw: pd.DataFrame
    lag: pd.DataFrame | None
    max_asymmetry: float
    max_asymmetry_pair: tuple[str, str] | None

    @property
    def series(self) -> list[str]:
        return list(self.distance.index)


def _pairwise(
    inp: SelectionInput, selector: BaseSelector, to_distance, lag: bool
) -> PairwiseMatrix:
    series = [inp.target, *inp.candidates]
    n = len(series)
    raw = np.full((n, n), np.nan)
    lags = np.full((n, n), np.nan) if lag else None
    for i, s in enumerate(series):
        sub = dataclasses.replace(inp, target=s, candidates=[c for c in series if c != s])
        res = selector.select(sub)
        per = res.diagnostics.get("per_candidate", {})
        for j, c in enumerate(series):
            if c == s:
                raw[i, j] = 0.0
                continue
            raw[i, j] = to_distance(res, c)
            if lags is not None:
                v = per.get(c, {}).get("avg_lag")
                lags[i, j] = np.nan if v is None else float(v)
    bad = [(series[i], series[j]) for i, j in zip(*np.nonzero(~np.isfinite(raw)), strict=True)]
    if bad:
        raise ValueError(f"{len(bad)} pairs have no finite distance, e.g. {bad[:5]}")
    asym = np.abs(raw - raw.T)
    i, j = np.unravel_index(int(np.argmax(asym)), asym.shape)
    max_asym = float(asym[i, j])
    tol = SYMMETRY_ATOL + SYMMETRY_RTOL * float(np.max(np.abs(raw)))
    if max_asym > tol:
        raise AssertionError(
            f"distance matrix is not symmetric: |d({series[i]},{series[j]}) - "
            f"d({series[j]},{series[i]})| = {max_asym:.3g} > {tol:.3g}"
        )
    if max_asym > 0:
        log.info("largest asymmetry %.3g (%s, %s)", max_asym, series[i], series[j])
    else:
        log.info("matrix exactly symmetric")
    frame = lambda a: pd.DataFrame(a, index=series, columns=series)  # noqa: E731
    return PairwiseMatrix(
        distance=frame((raw + raw.T) / 2),
        raw=frame(raw),
        lag=None if lags is None else frame(lags),
        max_asymmetry=max_asym,
        max_asymmetry_pair=(series[i], series[j]) if max_asym > 0 else None,
    )


def dtw_matrix(inp: SelectionInput, params: dict) -> PairwiseMatrix:
    """Full pairwise DTW distance matrix (E1) with the ``dtw`` selector and ``params``."""
    from fredpipe.selection.dtw.selector import DTWSelector

    sel = DTWSelector(**params)
    per = lambda res, c: float(res.diagnostics["per_candidate"][c]["distance"])  # noqa: E731
    return _pairwise(inp, sel, per, lag=True)


def correlation_matrix(inp: SelectionInput) -> PairwiseMatrix:
    """``1 - |rho|`` (Pearson, transformed view, training months) for every pair (E5)."""
    from fredpipe.selection.baselines.correlation import CorrelationSelector

    sel = CorrelationSelector(view="transformed", absolute=True)
    return _pairwise(inp, sel, lambda res, c: 1.0 - float(res.scores[c]), lag=False)


# ---------------------------------------------------------------------------- statistics


def neighbour_index(distance: np.ndarray, kmax: int) -> np.ndarray:
    """``n x kmax`` column indices of each row's nearest others, closest first.

    The series itself is excluded; ties keep the column order (stable sort).
    """
    d = np.array(distance, dtype=float, copy=True)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :kmax]


def _codes(labels) -> tuple[np.ndarray, list]:
    cats = sorted(pd.unique(pd.Series(labels)), key=str)
    lut = {c: i for i, c in enumerate(cats)}
    return np.array([lut[v] for v in labels], dtype=np.int64), cats


def _shares(nn: np.ndarray, codes: np.ndarray, ks: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Own-group share among the k nearest, for a batch of labelings.

    ``codes`` is ``B x n``. Returns ``(overall B x K, per_group B x G x K)``; a group's value is
    the mean over the series carrying that label.
    """
    same = codes[:, nn] == codes[:, :, None]  # B x n x kmax
    cum = np.cumsum(same, axis=2)
    kidx = np.asarray(ks) - 1
    share = cum[:, :, kidx] / np.asarray(ks, dtype=float)  # B x n x K
    overall = share.mean(axis=1)
    n_groups = int(codes.max()) + 1
    onehot = codes[:, :, None] == np.arange(n_groups)[None, None, :]  # B x n x G
    sizes = onehot.sum(axis=1)  # B x G
    per_group = np.einsum("bng,bnk->bgk", onehot, share) / np.maximum(sizes, 1)[:, :, None]
    return overall, per_group


def _ratio(d_pairs: np.ndarray, iu, ju, codes: np.ndarray) -> np.ndarray:
    """Mean within-group distance / mean between-group distance, per labeling (``B``)."""
    same = codes[:, iu] == codes[:, ju]
    n_w = same.sum(axis=1)
    n_b = (~same).sum(axis=1)
    w = (same * d_pairs).sum(axis=1) / np.where(n_w > 0, n_w, np.nan)
    b = ((~same) * d_pairs).sum(axis=1) / np.where(n_b > 0, n_b, np.nan)
    return w / b


def alignment_tests(
    distance: pd.DataFrame,
    labels: pd.Series,
    ks: list[int],
    n_perm: int,
    seed: int,
) -> pd.DataFrame:
    """Statistics (a)–(c) of E2 for one distance matrix and one labeling, with permutation tests.

    ``labels`` is indexed like ``distance``. The permutations shuffle the labels over the series
    (group sizes kept), ``n_perm`` times from ``numpy.random.default_rng(seed)``; p-values are
    one-sided with the +1 correction (:func:`fredpipe.analysis.stats.permutation_p`).

    Returns one row per statistic: ``statistic`` (``own_group_share`` (a), ``within_between_ratio``
    (b), ``nn_agreement`` (c)), ``k``, ``group`` (``"all"`` or a label), ``n_series``,
    ``observed``, ``perm_mean``, ``perm_sd``, ``p_value``, ``alternative`` and ``random_share``
    (the exact expectation of a share under random labels, ``(n_g - 1) / (n - 1)``).
    """
    series = list(distance.index)
    lab = labels.reindex(series)
    if lab.isna().any():
        raise ValueError(f"no label for {list(lab[lab.isna()].index)}")
    n = len(series)
    ks = sorted({int(k) for k in ks})
    if not ks or ks[0] < 1 or ks[-1] > n - 1:
        raise ValueError(f"ks must lie in 1..{n - 1}")
    all_k = sorted(set(ks) | {1})
    codes, cats = _codes(lab.to_numpy())
    d = distance.to_numpy(float)
    nn = neighbour_index(d, max(all_k))
    iu, ju = np.triu_indices(n, 1)
    d_pairs = d[iu, ju][None, :]

    obs_overall, obs_group = _shares(nn, codes[None, :], all_k)
    obs_ratio = _ratio(d_pairs, iu, ju, codes[None, :])

    rng = np.random.default_rng(seed)
    null_overall, null_group, null_ratio = [], [], []
    done = 0
    while done < n_perm:
        b = min(PERM_BATCH, n_perm - done)
        perm = rng.permuted(np.tile(codes, (b, 1)), axis=1)
        o, g = _shares(nn, perm, all_k)
        null_overall.append(o)
        null_group.append(g)
        null_ratio.append(_ratio(d_pairs, iu, ju, perm))
        done += b
    null_overall = np.concatenate(null_overall) if n_perm else np.empty((0, len(all_k)))
    null_group = np.concatenate(null_group) if n_perm else np.empty((0, len(cats), len(all_k)))
    null_ratio = np.concatenate(null_ratio) if n_perm else np.empty(0)

    sizes = np.bincount(codes, minlength=len(cats))
    rows: list[dict] = []

    def add(stat, k, group, n_series, obs, null, alternative, random_share):
        rows.append(
            {
                "statistic": stat,
                "k": k,
                "group": group,
                "n_series": int(n_series),
                "observed": float(obs),
                "perm_mean": float(np.nanmean(null)) if len(null) else math.nan,
                "perm_sd": float(np.nanstd(null)) if len(null) else math.nan,
                "p_value": permutation_p(obs, null, larger_is_extreme=alternative == "greater"),
                "alternative": alternative,
                "random_share": random_share,
            }
        )

    overall_random = float(np.mean((sizes[codes] - 1) / (n - 1)))
    for stat, stat_ks in (("own_group_share", ks), ("nn_agreement", [1])):
        for k in stat_ks:
            kk = all_k.index(k)
            add(
                stat,
                k,
                "all",
                n,
                obs_overall[0, kk],
                null_overall[:, kk],
                "greater",
                overall_random,
            )
            for gi, cat in enumerate(cats):
                add(
                    stat,
                    k,
                    cat,
                    sizes[gi],
                    obs_group[0, gi, kk],
                    null_group[:, gi, kk],
                    "greater",
                    float((sizes[gi] - 1) / (n - 1)),
                )
    add("within_between_ratio", None, "all", n, obs_ratio[0], null_ratio, "less", math.nan)
    out = pd.DataFrame(rows)
    out["k"] = out["k"].astype("Int64")
    return out


# ---------------------------------------------------------------------------- E6, E7


def nearest_neighbours(distance: pd.DataFrame) -> pd.Series:
    """Each series' nearest other series (ties: earlier column)."""
    nn = neighbour_index(distance.to_numpy(float), 1)[:, 0]
    return pd.Series([distance.columns[j] for j in nn], index=distance.index, name="neighbour")


def nn_group_table(distance: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E6 table: rows = a series' label, columns = its nearest neighbour's label.

    Returns ``(counts, row_shares)`` over every label in ``labels`` (zero rows/columns kept).
    """
    nn = nearest_neighbours(distance)
    lab = labels.reindex(distance.index)
    cats = sorted(pd.unique(lab), key=str)
    counts = pd.crosstab(
        pd.Categorical(lab.to_numpy(), categories=cats),
        pd.Categorical(lab.reindex(nn.to_numpy()).to_numpy(), categories=cats),
        dropna=False,
    )
    counts.index = pd.Index(cats, name="series_group")
    counts.columns = pd.Index(cats, name="neighbour_group")
    shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    return counts, shares


def cross_group_pairs(
    distance: pd.DataFrame,
    metadata: pd.DataFrame,
    lag: pd.DataFrame | None,
    group_col: str = "group_id",
) -> pd.DataFrame:
    """E6 list: every series whose nearest neighbour is in another group.

    ``dtw_avg_lag`` is DTW's average signed lag of the neighbour against the series (positive =
    the neighbour leads); ``mutual`` is true when each is the other's nearest neighbour.
    """
    nn = nearest_neighbours(distance)
    rows = []
    for s, t in nn.items():
        gs, gt = metadata.at[s, group_col], metadata.at[t, group_col]
        if gs == gt:
            continue
        rows.append(
            {
                "series": s,
                "series_description": metadata.at[s, "description"],
                "series_group": gs,
                "neighbour": t,
                "neighbour_description": metadata.at[t, "description"],
                "neighbour_group": gt,
                "distance": float(distance.at[s, t]),
                "dtw_avg_lag": math.nan if lag is None else float(lag.at[s, t]),
                "mutual": bool(nn[t] == s),
            }
        )
    cols = [
        "series", "series_description", "series_group", "neighbour", "neighbour_description",
        "neighbour_group", "distance", "dtw_avg_lag", "mutual",
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=cols).sort_values("distance", ignore_index=True)


def unique_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per unordered pair (a mutual pair appears once, under its first listed series)."""
    key = pairs.apply(lambda r: tuple(sorted((r["series"], r["neighbour"]))), axis=1)
    return pairs.loc[~key.duplicated()].reset_index(drop=True)


def indicator_overlap(pairs: pd.DataFrame, roles: pd.DataFrame, series: list[str]) -> pd.DataFrame:
    """E7(ii): cross-group nearest pairs that involve a leading or coincident indicator.

    ``roles`` has ``mnemonic`` and ``role``; only indicators in ``series`` (kept by cleaning)
    count. Pairs are unordered (:func:`unique_pairs`). For ``m`` indicators among ``n`` series,
    a random pair of distinct series involves at least one of them with probability
    ``1 - ((n - m) / n) * ((n - m - 1) / (n - 1))``. One row per role set (each role, then both).
    """
    up = unique_pairs(pairs)
    n = len(series)
    present = roles[roles["mnemonic"].isin(series)]
    out = []
    sets = [
        (r, set(present.loc[present["role"] == r, "mnemonic"]))
        for r in sorted(present["role"].unique())
    ]
    sets.append(("leading or coincident", set(present["mnemonic"])))
    for name, members in sets:
        m = len(members)
        hit = up["series"].isin(members) | up["neighbour"].isin(members)
        expected = 1 - ((n - m) / n) * ((n - m - 1) / (n - 1)) if n > 1 else math.nan
        out.append(
            {
                "role": name,
                "n_indicators_kept": m,
                "n_series": n,
                "n_cross_group_pairs": int(len(up)),
                "n_pairs_with_indicator": int(hit.sum()),
                "observed_share": float(hit.mean()) if len(up) else math.nan,
                "expected_share_random_pairs": expected,
                "indicators_in_pairs": ";".join(
                    sorted(set(up.loc[hit, "series"]).union(up.loc[hit, "neighbour"]) & members)
                ),
            }
        )
    return pd.DataFrame(out)


def trend_labels(metadata: pd.DataFrame, series: list[str]) -> pd.Series:
    """E7(i) labels: trend type from each series' tcode (:data:`TREND_TYPE`)."""
    return pd.Series(
        [TREND_TYPE[int(metadata.at[s, "tcode"])] for s in series], index=series, name="trend"
    )
