"""DTW experiment v1 vs v1t: DTW on levels vs on the transformed view (docs/experiments/dtw-v1t.md).

EXPLORATORY: tables and plots only, no significance tests. The pre-registered rules (F4, H5–H7)
apply within each experiment; this module only puts their existing outputs side by side.

Reads existing outputs only, and trains nothing:
- ``runs/<exp>/selection/<target>/{dtw,correlation}/selection.csv`` of both experiments;
- each experiment's Q2 analysis folder (``by_selector_k.csv``, ``cutoff_summary.json``).

Writes ``ranking_overlap.csv``, ``neighbours_side_by_side.csv``, ``rmse_vs_k_v1_vs_v1t.png``,
``cutoff_comparison.csv`` and ``dtw_view_comparison_summary.md``.

A real/nominal column is not added: the FRED-MD descriptions do not mark it reliably (only some
real series say "Real"; IP indexes, employment and housing counts do not; rates are neither).
"""

from __future__ import annotations

import json
import logging
import math
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy import stats

from fredpipe.analysis.markdown import md_table

log = logging.getLogger("fredpipe.analysis.view_comparison")

SUMMARY_NAME = "dtw_view_comparison_summary.md"
PLOT_NAME = "rmse_vs_k_v1_vs_v1t.png"
RANKINGS = ("dtw_levels", "dtw_transformed", "correlation")
PAIRS = list(combinations(RANKINGS, 2))  # levels-transformed, levels-corr, transformed-corr
TOP_N = 40
F4_KEYS = ("best_k", "cutoff_1se", "detrimental_from", "dtw_stops_beating_random")


# ---------------------------------------------------------------------------- rankings


def read_ranking(path: Path) -> pd.DataFrame:
    """A ranking ``selection.csv`` sorted by ``order`` (columns order, mnemonic, group_name)."""
    df = pd.read_csv(path)
    if not (df["kind"] == "ranking").all():
        raise ValueError(f"{path} is not a ranking")
    return df.sort_values("order", ignore_index=True)


def overlap(a: list[str], b: list[str], k: int) -> tuple[int, float]:
    """Size of the intersection of the two top-k sets, and their Jaccard index |A∩B| / |A∪B|."""
    sa, sb = set(a[:k]), set(b[:k])
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter, (inter / union if union else math.nan)


def spearman(a: list[str], b: list[str]) -> float:
    """Spearman correlation of two full rankings of the same candidates (rank 1 = first)."""
    if set(a) != set(b):
        raise ValueError("rankings cover different candidates")
    ra = {m: i for i, m in enumerate(a)}
    rb = {m: i for i, m in enumerate(b)}
    names = sorted(ra)
    return float(stats.spearmanr([ra[m] for m in names], [rb[m] for m in names]).statistic)


def ranking_overlap(rankings: dict[str, list[str]], ks: list[int]) -> pd.DataFrame:
    """One row per (pair, k): overlap count, Jaccard, and the pair's full-ranking Spearman."""
    rows = []
    for x, y in PAIRS:
        rho = spearman(rankings[x], rankings[y])
        for k in ks:
            n, j = overlap(rankings[x], rankings[y], k)
            rows.append(
                {"pair": f"{x} vs {y}", "k": k, "overlap": n, "jaccard": j, "spearman_full": rho}
            )
    return pd.DataFrame(rows)


def side_by_side(frames: dict[str, pd.DataFrame], n: int = TOP_N) -> pd.DataFrame:
    """Top ``n`` of each ranking with its FRED-MD group name, one row per rank."""
    out = pd.DataFrame({"rank": range(1, n + 1)})
    for name, df in frames.items():
        top = df.head(n).reset_index(drop=True)
        out[f"{name}"] = top["mnemonic"]
        out[f"{name}_group"] = top["group_name"]
    return out


# ---------------------------------------------------------------------------- Q2 outputs


def read_q2(q2_dir: Path) -> tuple[pd.DataFrame, dict]:
    """``by_selector_k.csv`` (k and draw as strings) and ``cutoff_summary.json``."""
    for f in ("by_selector_k.csv", "cutoff_summary.json"):
        if not (q2_dir / f).exists():
            raise FileNotFoundError(
                f"{q2_dir / f} not found: run scripts/q2_cutoff_analysis.py first, or pass the "
                "Q2 folder explicitly (--v1-q2 / --v1t-q2)"
            )
    by = pd.read_csv(q2_dir / "by_selector_k.csv", dtype={"k": str, "draw": str})
    return by, json.loads((q2_dir / "cutoff_summary.json").read_text())


def cutoff_comparison(summaries: dict[str, dict]) -> pd.DataFrame:
    """F4 quantities of each experiment, overall (primary) and COVID-excluded (secondary)."""
    rows = []
    for exp, s in summaries.items():
        for role in ("primary", "secondary"):
            r = s[role]
            rows.append(
                {
                    "experiment": exp,
                    "period": r["period"],
                    # None = no k qualifies (e.g. no DM test significant after Holm)
                    **{k: "none" if r.get(k) is None else r.get(k) for k in F4_KEYS},
                    "best_rmse_mean": r.get("best_rmse_mean"),
                    "best_rmse_se": r.get("best_rmse_se"),
                }
            )
    return pd.DataFrame(rows)


def curves(by_v1: pd.DataFrame, by_v1t: pd.DataFrame, period: str) -> dict:
    """Mean RMSE vs k (n_selected) per line, the random band, and the flat target_only/AR."""

    def line(by, sel):
        t = by[(by.period == period) & (by.selector == sel) & (by.draw != "across_draws")]
        return t.sort_values("n_selected")[["k", "n_selected", "rmse_mean", "rmse_se"]]

    def flat(by, sel, col):
        t = by[(by.period == period) & (by.selector == sel)]
        return float(t[col].iloc[0]) if len(t) else math.nan

    band = by_v1t[
        (by_v1t.period == period)
        & (by_v1t.selector == "random_k")
        & (by_v1t.draw == "across_draws")
    ].sort_values("n_selected")
    return {
        "dtw_levels": line(by_v1, "dtw"),
        "dtw_transformed": line(by_v1t, "dtw"),
        "correlation": line(by_v1t, "correlation"),
        "band": band[["k", "n_selected", "rmse_mean", "rmse_p10_draws", "rmse_p90_draws"]],
        "target_only": flat(by_v1t, "target_only", "rmse_mean"),
        "ar": flat(by_v1t, "dtw", "ar_rmse"),
    }


def rmse_table(c: dict) -> pd.DataFrame:
    """Side-by-side mean RMSE per k for the summary."""
    t = c["dtw_levels"][["k", "n_selected", "rmse_mean"]].rename(
        columns={"rmse_mean": "dtw_levels"}
    )
    for name in ("dtw_transformed", "correlation"):
        t = t.merge(
            c[name][["k", "rmse_mean"]].rename(columns={"rmse_mean": name}), on="k", how="outer"
        )
    t = t.merge(
        c["band"][["k", "rmse_p10_draws", "rmse_p90_draws"]].rename(
            columns={"rmse_p10_draws": "random_p10", "rmse_p90_draws": "random_p90"}
        ),
        on="k",
        how="left",
    )
    t = t.sort_values("n_selected", ignore_index=True)
    t["n_selected"] = t["n_selected"].astype(int)
    return t


# ---------------------------------------------------------------------------- runner


def _ks(run_dir: Path, sel: str = "dtw") -> list[int]:
    rl = pd.read_csv(run_dir / "run_list.csv", dtype={"k": str})
    ks = {int(k) for k in rl.loc[rl.selector == sel, "k"].dropna() if k.isdigit()}
    return sorted(k for k in ks if k > 0)


def _target_dir(run_dir: Path) -> Path:
    targets = sorted(p for p in (run_dir / "selection").iterdir() if p.is_dir())
    if len(targets) != 1:
        raise ValueError(f"expected one target in {run_dir / 'selection'}, found {targets}")
    return targets[0]


def run_view_comparison(
    v1: str,
    v1t: str,
    outputs_root: str | Path = "outputs",
    out_dir: str | Path | None = None,
    v1_q2: str | Path | None = None,
    v1t_q2: str | Path | None = None,
) -> dict:
    """Compare experiments ``v1`` (DTW on levels) and ``v1t`` (DTW on the transformed view).

    ``v1``/``v1t`` name folders under ``<outputs>/runs``; their Q2 folders default to
    ``<outputs>/analysis/dtw/q2/<name>``.
    """
    root = Path(outputs_root)
    out = (
        Path(out_dir)
        if out_dir
        else root / "analysis" / "dtw" / "view_comparison" / "dtw_v1_vs_v1t"
    )
    out.mkdir(parents=True, exist_ok=True)
    r1, rt = root / "runs" / v1, root / "runs" / v1t
    t1, tt = _target_dir(r1), _target_dir(rt)
    if t1.name != tt.name:
        raise ValueError(f"targets differ: {t1.name} vs {tt.name}")
    frames = {
        "dtw_levels": read_ranking(t1 / "dtw" / "selection.csv"),
        "dtw_transformed": read_ranking(tt / "dtw" / "selection.csv"),
        "correlation": read_ranking(tt / "correlation" / "selection.csv"),
    }
    corr_v1 = read_ranking(t1 / "correlation" / "selection.csv")
    corr_same = list(corr_v1["mnemonic"]) == list(frames["correlation"]["mnemonic"])
    rankings = {k: list(v["mnemonic"]) for k, v in frames.items()}
    ks = _ks(rt)
    ov = ranking_overlap(rankings, ks)
    ov.to_csv(out / "ranking_overlap.csv", index=False)
    sbs = side_by_side(frames)
    sbs.to_csv(out / "neighbours_side_by_side.csv", index=False)

    by1, s1 = read_q2(Path(v1_q2) if v1_q2 else root / "analysis" / "dtw" / "q2" / v1)
    byt, st = read_q2(Path(v1t_q2) if v1t_q2 else root / "analysis" / "dtw" / "q2" / v1t)
    cc = cutoff_comparison({v1: s1, v1t: st})
    cc.to_csv(out / "cutoff_comparison.csv", index=False)
    cv = {p: curves(by1, byt, p) for p in ("overall", "covid_excluded")}
    from fredpipe.analysis.plots import plot_rmse_vs_k_views

    plot_rmse_vs_k_views(cv, s1["target"], out / PLOT_NAME)
    info = {
        "v1": v1,
        "v1t": v1t,
        "target": t1.name,
        "ks": ks,
        "correlation_ranking_identical_in_v1_and_v1t": corr_same,
    }
    (out / SUMMARY_NAME).write_text(_summary(info, ov, sbs, cc, cv))
    return info


def _paragraph(info, ov, cc, cv) -> str:
    def ovl(pair, k):
        r = ov[(ov.pair == pair) & (ov.k == k)]
        return f"{int(r.overlap.iloc[0])} of {k}" if len(r) else "n/a"

    lv_c, tr_c, lv_tr = (
        "dtw_levels vs correlation",
        "dtw_transformed vs correlation",
        "dtw_levels vs dtw_transformed",
    )
    ks = [k for k in (5, 10, 20) if k in info["ks"]]
    rho = ov.drop_duplicates("pair").set_index("pair")["spearman_full"]
    cut = cc.set_index(["experiment", "period"])
    s = [
        "This comparison is exploratory: it puts the two experiments' existing outputs side by "
        "side and makes no new significance claims.",
        "Top-k overlap with correlation at k = "
        + ", ".join(str(k) for k in ks)
        + f": DTW-levels {', '.join(ovl(lv_c, k) for k in ks)}; DTW-transformed "
        + f"{', '.join(ovl(tr_c, k) for k in ks)}. DTW-levels vs DTW-transformed: "
        + f"{', '.join(ovl(lv_tr, k) for k in ks)}.",
        "Spearman correlation of the full rankings: "
        + "; ".join(f"{p} {rho[p]:.3f}" for p in rho.index)
        + ".",
    ]
    for period in ("overall", "covid_excluded"):
        b1 = cut.loc[(info["v1"], period)]
        bt = cut.loc[(info["v1t"], period)]
        s.append(
            f"F4 ({period}): best_k {b1.best_k} (v1) vs {bt.best_k} (v1t); cutoff_1se "
            f"{b1.cutoff_1se} vs {bt.cutoff_1se}; dtw_stops_beating_random "
            f"{b1.dtw_stops_beating_random} vs {bt.dtw_stops_beating_random}."
        )
    t = rmse_table(cv["overall"])
    t = t[t.n_selected > 0]
    below_ar_1 = int((t.dtw_levels < cv["overall"]["ar"]).sum())
    below_ar_t = int((t.dtw_transformed < cv["overall"]["ar"]).sum())
    s.append(
        f"Overall, DTW-levels has mean test RMSE below AR at {below_ar_1} of {len(t)} k values "
        f"and DTW-transformed at {below_ar_t} of {len(t)}."
    )
    if not info["correlation_ranking_identical_in_v1_and_v1t"]:
        s.append("WARNING: the correlation rankings of v1 and v1t differ.")
    return " ".join(s)


def _summary(info, ov, sbs, cc, cv) -> str:
    wide = ov.pivot(index="k", columns="pair", values="overlap").reset_index()
    jac = ov.pivot(index="k", columns="pair", values="jaccard").reset_index()
    rho = ov.drop_duplicates("pair")[["pair", "spearman_full"]]
    L = [
        f"# DTW view comparison: {info['v1']} (levels) vs {info['v1t']} (transformed)",
        "",
        "**Exploratory.** Design: `docs/experiments/dtw-v1t.md`. The pre-registered rules apply "
        "within each experiment; this file only sets their outputs side by side, with no new "
        "tests. Tables only; no interpretation.",
        "",
        "## Summary",
        "",
        _paragraph(info, ov, cc, cv),
        "",
        "## Cutoff rule F4, both experiments",
        "",
        md_table(cc, 5),
        "",
        "## Top-k overlap (count)",
        "",
        md_table(wide),
        "",
        "## Top-k overlap (Jaccard)",
        "",
        md_table(jac, 3),
        "",
        "## Spearman correlation of the full rankings",
        "",
        md_table(rho, 3),
        "",
    ]
    for period in ("overall", "covid_excluded"):
        c = cv[period]
        L += [
            f"## Mean test RMSE by k: {period}",
            "",
            f"target_only {c['target_only']:.5f}; AR {c['ar']:.5f}. Random-k: 10th–90th "
            "percentile of the 20 draws' mean RMSE (v1t runs).",
            "",
            md_table(rmse_table(c), 5),
            "",
        ]
    L += [
        f"## Top {TOP_N} of each ranking",
        "",
        "No real/nominal column: the FRED-MD descriptions do not mark it reliably.",
        "",
        md_table(sbs),
        "",
        "## Files",
        "",
        "`ranking_overlap.csv`, `neighbours_side_by_side.csv`, `cutoff_comparison.csv`, "
        f"`{PLOT_NAME}`.",
        "",
    ]
    return "\n".join(L)
