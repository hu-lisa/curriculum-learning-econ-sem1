"""FRED-MD group mix of any ranking or subset vs random selection (F17)."""

from __future__ import annotations

import pandas as pd

from fredpipe.selection.base import SelectionResult


def group_report(
    result: SelectionResult,
    metadata: pd.DataFrame,
    target: str,
    candidates: list[str],
    ks: list[int] | None = None,
) -> pd.DataFrame | None:
    """Group counts of the chosen series, per k for rankings, once for subsets.

    Columns: ``k``, ``group_<g>`` counts, ``share_target_group`` (share of chosen series in the
    target's group) and the random expectation: ``random_share_target_group`` (the target group's
    share of the candidate pool) and ``exp_group_<g>`` (k × the group's pool share).
    Returns ``None`` for derived outputs (their columns are not FRED-MD series).
    """
    if result.kind == "derived":
        return None
    groups = metadata["group_id"].astype(int)
    pool = groups.reindex(candidates)
    all_groups = sorted(set(pool.dropna().astype(int)))
    pool_share = pool.value_counts(normalize=True)
    tgt_group = int(groups.get(target, 0))
    if result.kind == "ranking":
        n = len(result.selected)
        ks = sorted({min(int(k), n) for k in (ks or [n])} | {n})
        sets = [(k, result.selected[:k]) for k in ks if k > 0]
    else:
        sets = [(len(result.selected), list(result.selected))]
    rows = []
    for k, chosen in sets:
        g = groups.reindex(chosen).astype(int)
        row: dict = {"k": k}
        for gid in all_groups:
            row[f"group_{gid}"] = int((g == gid).sum())
        row["share_target_group"] = float((g == tgt_group).mean()) if len(g) else float("nan")
        row["random_share_target_group"] = float(pool_share.get(tgt_group, 0.0))
        for gid in all_groups:
            row[f"exp_group_{gid}"] = float(k * pool_share.get(gid, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)
