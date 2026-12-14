"""DTW experiment v1, Q2: how many DTW-closest series help? (docs/experiments/dtw-v1.md, F4, H1–H7)

Reads ONLY the runs in the experiment's current ``run_list.csv`` and their ``predictions.csv``
(plus the benchmarks' predictions for AR). Nothing is trained.

- **Per setting** (selector, k, draw): the seed-averaged forecast (month-by-month mean of the
  seeds' forecasts), and RMSE mean, sd and se (sd / sqrt(n_seeds)) over the seeds' individual
  RMSEs, RMSE relative to AR, for ``overall``, ``recession``, ``expansion`` and
  ``covid_excluded`` (2020-03..2021-06 dropped, H4), with month counts.
- **Cutoff (F4)** on DTW's mean RMSE over k (k=0 is the shared ``target_only`` run):
  ``best_k`` = lowest mean; ``cutoff_1se`` = largest k with mean <= mean(best) + se(best);
  ``detrimental_from`` = smallest k > best_k whose seed-averaged forecast is significantly worse
  than best_k's (DM-HLN, one-sided, 5%, Holm within the family); ``dtw_stops_beating_random`` =
  smallest k >= 1 where DTW's mean RMSE is not below the 10th percentile of random-k's draw
  means. Primary on ``overall``; the same on ``covid_excluded`` is the secondary result.
- **DM families (H6, H7)**, each Holm-corrected within itself and period: (1) DTW vs
  ``target_only`` at each k >= 1 (two-sided); (2) DTW vs random-k at each k >= 1, DTW's
  seed-averaged forecast against the mean of the draws' seed-averaged forecasts (two-sided),
  with the share of draws whose mean RMSE is above DTW's; (3) best_k vs each larger k
  (one-sided: the larger k is worse). Raw and Holm p-values are both reported.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.analysis.markdown import md_table
from fredpipe.analysis.stats import holm
from fredpipe.evaluate.dm_test import dm_test
from fredpipe.utils.hashing import to_jsonable

log = logging.getLogger("fredpipe.analysis.cutoff")

SUMMARY_NAME = "dtw_q2_summary.md"
PLOT_NAME = "rmse_vs_k.png"
COVID = (pd.Period("2020-03", "M"), pd.Period("2021-06", "M"))  # H4
PERIODS = ("overall", "recession", "expansion", "covid_excluded")
DM_PERIODS = ("overall", "covid_excluded")  # primary, secondary
ALPHA = 0.05
FOCUS = "dtw"
SHARED_K0 = "target_only"
RANDOM = "random_k"


# ---------------------------------------------------------------------------- loading


def _k_label(selector: str, k) -> str:
    if selector == SHARED_K0:
        return "0"
    if k is None or (isinstance(k, float) and math.isnan(k)) or k == "":
        return "sub"
    try:
        return str(int(float(k)))
    except (TypeError, ValueError):
        return str(k)


def load_runs(exp_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Runs of the current ``run_list.csv`` and their predictions.

    Returns ``(runs, preds, missing)``: ``runs`` has one row per run with predictions (run_id,
    target, selector, draw, k (label: ``"0"``, ``"5"``, ``"all"``, ``"sub"``), n_selected, seed),
    ``preds`` is long (run_id, date, y_true, y_pred, is_recession) and ``missing`` lists run ids
    with no ``predictions.csv`` yet.
    """
    rl = pd.read_csv(exp_dir / "run_list.csv", dtype={"k": str})
    rows, frames, missing = [], [], []
    for r in rl.itertuples(index=False):
        rdir = exp_dir / r.run_id
        pfile = rdir / "predictions.csv"
        if not pfile.exists():
            missing.append(r.run_id)
            continue
        p = pd.read_csv(pfile)
        p["date"] = pd.PeriodIndex(p["date"], freq="M")
        p.insert(0, "run_id", r.run_id)
        frames.append(p)
        sfile = rdir / "selected_series.csv"
        n_sel = len(pd.read_csv(sfile)) if sfile.exists() else np.nan
        draw = r.draw if pd.notna(r.draw) else -1
        rows.append(
            {
                "run_id": r.run_id,
                "target": r.target,
                "selector": r.selector,
                "draw": int(draw),
                "k": _k_label(r.selector, r.k),
                "n_selected": n_sel,
                "seed": int(r.seed),
            }
        )
    if missing:
        log.warning("%d run(s) in run_list.csv have no predictions.csv yet", len(missing))
    runs = pd.DataFrame(rows)
    preds = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return runs, preds, missing


def period_mask(dates: pd.PeriodIndex, is_recession: np.ndarray, period: str) -> np.ndarray:
    """Months of ``period`` (the published-value filter is applied separately)."""
    is_rec = np.asarray(is_recession, dtype=bool)
    if period == "overall":
        return np.ones(len(dates), dtype=bool)
    if period == "recession":
        return is_rec
    if period == "expansion":
        return ~is_rec
    if period == "covid_excluded":
        return ~((dates >= COVID[0]) & (dates <= COVID[1]))
    raise ValueError(f"unknown period {period!r}")


def _rmse(y: np.ndarray, f: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(f)
    return float(np.sqrt(np.mean((y[ok] - f[ok]) ** 2))) if ok.any() else math.nan


# ---------------------------------------------------------------------------- per setting


def forecast_table(runs: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Wide table: index = date, columns = run_id (y_pred), plus ``y_true`` and ``is_recession``."""
    wide = preds.pivot(index="date", columns="run_id", values="y_pred")
    truth = preds.groupby("date")[["y_true", "is_recession"]].first()
    if not np.allclose(
        preds.groupby("date")["y_true"].agg(lambda s: s.max() - s.min()).fillna(0), 0
    ):
        raise ValueError("runs disagree on y_true")
    return wide.join(truth).sort_index()


def summarise_settings(
    runs: pd.DataFrame, table: pd.DataFrame, ar: pd.Series | None
) -> tuple[pd.DataFrame, dict]:
    """``by_selector_k`` rows (one per setting x period) and the seed-averaged forecasts.

    Returns ``(frame, ensembles)`` with ``ensembles[(selector, k, draw)]`` = seed-averaged
    forecast (Series over dates).
    """
    dates = table.index
    y = table["y_true"].to_numpy(float)
    rec = table["is_recession"].to_numpy(bool)
    published = np.isfinite(y)
    ens: dict[tuple, pd.Series] = {}
    rows = []
    for (sel, k, draw), g in runs.groupby(["selector", "k", "draw"], sort=False):
        f = table[list(g["run_id"])]
        ens[(sel, k, draw)] = f.mean(axis=1)
        n_sel = g["n_selected"].median()
        for period in PERIODS:
            m = published & period_mask(dates, rec, period)
            per_seed = np.array([_rmse(y[m], f[c].to_numpy(float)[m]) for c in f.columns])
            n = int(np.isfinite(per_seed).sum())
            sd = float(np.nanstd(per_seed, ddof=1)) if n > 1 else math.nan
            ar_rmse = _rmse(y[m], ar.to_numpy(float)[m]) if ar is not None else math.nan
            mean = float(np.nanmean(per_seed)) if n else math.nan
            rows.append(
                {
                    "selector": sel,
                    "k": k,
                    "n_selected": n_sel,
                    "draw": draw,
                    "period": period,
                    "n_months": int(m.sum()),
                    "n_seeds": n,
                    "rmse_mean": mean,
                    "rmse_sd": sd,
                    "rmse_se": sd / math.sqrt(n) if n > 1 else math.nan,
                    "rmse_seed_avg_forecast": _rmse(y[m], ens[(sel, k, draw)].to_numpy(float)[m]),
                    "ar_rmse": ar_rmse,
                    "rel_rmse_ar": mean / ar_rmse if ar_rmse and np.isfinite(ar_rmse) else math.nan,
                    "rmse_p10_draws": math.nan,
                    "rmse_p90_draws": math.nan,
                    "n_draws": 1,
                }
            )
    df = pd.DataFrame(rows)
    rk = df[df.selector == RANDOM]
    band = []
    for (k, period), g in rk.groupby(["k", "period"], sort=False):
        v = g["rmse_mean"].to_numpy(float)
        band.append(
            {
                "selector": RANDOM,
                "k": k,
                "n_selected": g["n_selected"].median(),
                "draw": "across_draws",
                "period": period,
                "n_months": int(g["n_months"].iloc[0]),
                "n_seeds": int(g["n_seeds"].sum()),
                "rmse_mean": float(np.nanmean(v)),
                "rmse_sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else math.nan,
                "rmse_se": math.nan,
                "rmse_seed_avg_forecast": math.nan,
                "ar_rmse": float(g["ar_rmse"].iloc[0]),
                "rel_rmse_ar": float(np.nanmean(v)) / float(g["ar_rmse"].iloc[0]),
                "rmse_p10_draws": float(np.nanpercentile(v, 10)),
                "rmse_p90_draws": float(np.nanpercentile(v, 90)),
                "n_draws": len(v),
            }
        )
    df["draw"] = df["draw"].astype(object)
    if band:
        df = pd.concat([df, pd.DataFrame(band)], ignore_index=True)
    return df, ens


# ---------------------------------------------------------------------------- F4 rules


def one_se_rule(ks: list, mean: np.ndarray, se: np.ndarray) -> dict:
    """F4 best k and one-standard-error cutoff. ``ks`` must be in increasing size order.

    ``best_k`` = lowest mean (ties: the smaller k); ``cutoff_1se`` = the largest k with
    ``mean <= mean[best] + se[best]`` (se NaN counts as 0).
    """
    mean = np.asarray(mean, float)
    se = np.asarray(se, float)
    b = int(np.nanargmin(mean))
    thr = mean[b] + (se[b] if np.isfinite(se[b]) else 0.0)
    within = np.flatnonzero(mean <= thr)
    return {
        "best_k": ks[b],
        "best_rmse_mean": float(mean[b]),
        "best_rmse_se": float(se[b]),
        "threshold": float(thr),
        "cutoff_1se": ks[int(within.max())],
    }


def first_significant_above(ks: list, best_k, p_holm: dict, alpha: float = ALPHA):
    """Smallest k after ``best_k`` (in ``ks`` order) whose Holm p-value is below ``alpha``."""
    for k in ks[ks.index(best_k) + 1 :]:
        p = p_holm.get(k, math.nan)
        if np.isfinite(p) and p < alpha:
            return k
    return None


def stops_beating_random(ks: list, dtw_mean: dict, p10: dict):
    """Smallest k >= 1 where DTW's mean RMSE is not below random-k's 10th percentile."""
    for k in ks:
        if k == "0" or k not in p10 or not np.isfinite(p10[k]):
            continue
        if not dtw_mean[k] < p10[k]:
            return k
    return None


# ---------------------------------------------------------------------------- DM families


def _dm(y, f1, f2, mask, alternative):
    ok = mask & np.isfinite(y) & np.isfinite(f1) & np.isfinite(f2)
    stat, p = dm_test(y[ok] - f1[ok], y[ok] - f2[ok], h=1, alternative=alternative)
    return stat, p, int(ok.sum())


def _mean_rmse(bp: pd.DataFrame, sel: str, k: str) -> pd.Series:
    return bp.loc[(bp.selector == sel) & (bp.k == k), "rmse_mean"]


def dm_families(
    table: pd.DataFrame,
    ens: dict,
    by: pd.DataFrame,
    dtw_ks: list[str],
    best_k: dict[str, str],
) -> pd.DataFrame:
    """The three pre-registered DM families (H6) for each period in :data:`DM_PERIODS`."""
    dates = table.index
    y = table["y_true"].to_numpy(float)
    rec = table["is_recession"].to_numpy(bool)
    rows = []

    def f_of(sel, k, draw=-1):
        if k == "0":
            return ens[(SHARED_K0, "0", -1)].to_numpy(float)
        return ens[(sel, k, draw)].to_numpy(float)

    rand_draws: dict[str, list[int]] = {}
    for sel, k, draw in ens:
        if sel == RANDOM:
            rand_draws.setdefault(k, []).append(draw)
    for period in DM_PERIODS:
        mask = period_mask(dates, rec, period)
        bp = by[(by.period == period) & (by.draw.astype(str) != "across_draws")]
        for k in dtw_ks:
            if k == "0":
                continue
            s, p, n = _dm(y, f_of(FOCUS, k), f_of(SHARED_K0, "0"), mask, "two-sided")
            rows.append(dict(family="1 dtw vs target_only", period=period, k=k,
                             comparison=f"dtw k={k} vs target_only", n_months=n, dm_stat=s,
                             alternative="two-sided", p_raw=p))  # fmt: skip
            if k in rand_draws:
                draws = sorted(rand_draws[k])
                f_rand = np.mean([f_of(RANDOM, k, d) for d in draws], axis=0)
                s, p, n = _dm(y, f_of(FOCUS, k), f_rand, mask, "two-sided")
                dtw_m = float(_mean_rmse(bp, FOCUS, k).iloc[0])
                draw_m = _mean_rmse(bp, RANDOM, k).to_numpy(float)
                rows.append(dict(family="2 dtw vs random_k", period=period, k=k,
                                 comparison=f"dtw k={k} vs mean of {len(draws)} random draws",
                                 n_months=n, dm_stat=s, alternative="two-sided", p_raw=p,
                                 share_draws_above_dtw=float(np.mean(draw_m > dtw_m))))  # fmt: skip
        b = best_k[period]
        for k in dtw_ks[dtw_ks.index(b) + 1 :]:
            s, p, n = _dm(y, f_of(FOCUS, k), f_of(FOCUS, b), mask, "greater")
            rows.append(dict(family="3 best_k vs larger k", period=period, k=k,
                             comparison=f"dtw k={k} worse than best k={b}", n_months=n,
                             dm_stat=s, alternative="greater", p_raw=p))  # fmt: skip
    out = pd.DataFrame(rows)
    if "share_draws_above_dtw" not in out:
        out["share_draws_above_dtw"] = math.nan
    out["p_holm"] = math.nan
    for _, idx in out.groupby(["family", "period"]).groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_raw"].to_numpy(float))
    out["significant_5pct_holm"] = out["p_holm"] < ALPHA
    return out


# ---------------------------------------------------------------------------- runner


def _k_order(by: pd.DataFrame, sel: str) -> list[str]:
    t = by[(by.selector == sel) & (by.period == "overall")]
    t = t.drop_duplicates("k").sort_values("n_selected", kind="stable")
    return list(t["k"])


def cutoff_analysis(by: pd.DataFrame, table, ens, period: str) -> tuple[dict, list[str]]:
    """F4 numbers for DTW on ``period`` (DM-free part); returns (summary, dtw k order)."""
    bp = by[(by.period == period) & (by.draw.astype(str) != "across_draws")]
    dtw = bp[bp.selector == FOCUS].copy()
    k0 = bp[bp.selector == SHARED_K0]
    if not len(k0):
        raise ValueError("no target_only runs: k=0 of the DTW curve is missing")
    curve = pd.concat([k0.assign(k="0"), dtw]).sort_values("n_selected", kind="stable")
    ks = list(curve["k"])
    res = one_se_rule(ks, curve["rmse_mean"].to_numpy(), curve["rmse_se"].to_numpy())
    band = by[(by.period == period) & (by.selector == RANDOM) & (by.draw == "across_draws")]
    p10 = dict(zip(band["k"], band["rmse_p10_draws"], strict=True))
    res["dtw_stops_beating_random"] = stops_beating_random(
        ks, dict(zip(curve["k"], curve["rmse_mean"], strict=True)), p10
    )
    res["n_selected"] = dict(zip(curve["k"], curve["n_selected"].astype(float), strict=True))
    return res, ks


def run_q2(experiment: str, outputs_root: str | Path = "outputs", out_dir=None) -> dict:
    """Run the Q2 analysis for ``experiment``; writes into ``out_dir`` and returns the summary."""
    root = Path(outputs_root)
    exp_dir = root / "runs" / experiment
    out = Path(out_dir) if out_dir else root / "analysis" / "dtw" / "q2" / experiment
    out.mkdir(parents=True, exist_ok=True)
    runs, preds, missing = load_runs(exp_dir)
    if runs.empty:
        raise ValueError(f"no finished runs in {exp_dir / 'run_list.csv'}")
    targets = sorted(runs["target"].unique())
    if len(targets) != 1:
        raise ValueError(f"Q2 expects one target, found {targets}")
    target = targets[0]
    table = forecast_table(runs, preds)
    bfile = exp_dir / "benchmarks" / target / "predictions.csv"
    ar = None
    if bfile.exists():
        b = pd.read_csv(bfile)
        b.index = pd.PeriodIndex(b["date"], freq="M")
        ar = b["ar"].reindex(table.index)
    by, ens = summarise_settings(runs, table, ar)
    by.to_csv(out / "by_selector_k.csv", index=False)

    summary: dict = {"experiment": experiment, "target": target}
    best: dict[str, str] = {}
    dtw_ks: list[str] = []
    for period, role in (("overall", "primary"), ("covid_excluded", "secondary")):
        res, dtw_ks = cutoff_analysis(by, table, ens, period)
        best[period] = res["best_k"]
        summary[role] = {"period": period, **res}
    dm = dm_families(table, ens, by, dtw_ks, best)
    dm.to_csv(out / "dm_tests.csv", index=False)
    for period, role in (("overall", "primary"), ("covid_excluded", "secondary")):
        f3 = dm[(dm.family.str.startswith("3")) & (dm.period == period)]
        summary[role]["detrimental_from"] = first_significant_above(
            dtw_ks, best[period], dict(zip(f3["k"], f3["p_holm"], strict=True))
        )
    summary["rules"] = {
        "best_k": "lowest mean test RMSE over seeds (k=0 = target_only)",
        "cutoff_1se": "largest k with mean RMSE <= mean(best) + se(best), se = sd/sqrt(n_seeds)",
        "detrimental_from": "smallest k > best_k worse than best_k: DM-HLN one-sided 5%, Holm "
        "over family 3",
        "dtw_stops_beating_random": "smallest k >= 1 where DTW mean RMSE is not below the "
        "random-k 10th percentile of draw means",
        "covid_excluded": f"{COVID[0]}..{COVID[1]} dropped (secondary)",
    }
    summary["runs"] = {
        "in_run_list": int(len(runs) + len(missing)),
        "with_predictions": int(len(runs)),
        "missing_predictions": len(missing),
        "by_selector": runs.groupby("selector").size().to_dict(),
    }
    (out / "cutoff_summary.json").write_text(json.dumps(to_jsonable(summary), indent=2))
    from fredpipe.analysis.plots import plot_rmse_vs_k

    plot_rmse_vs_k(by, summary["primary"], target, out / PLOT_NAME)
    (out / SUMMARY_NAME).write_text(_summary(summary, by, dm, missing))
    return summary


def _summary(summary: dict, by: pd.DataFrame, dm: pd.DataFrame, missing: list[str]) -> str:
    def rule_table(role):
        s = summary[role]
        keys = ["best_k", "best_rmse_mean", "best_rmse_se", "threshold", "cutoff_1se",
                "detrimental_from", "dtw_stops_beating_random"]  # fmt: skip
        return md_table(pd.DataFrame([(k, s.get(k)) for k in keys], columns=["item", "value"]), 5)

    cols = ["selector", "k", "n_selected", "draw", "n_months", "n_seeds", "rmse_mean", "rmse_sd",
            "rmse_se", "rel_rmse_ar", "rmse_p10_draws", "rmse_p90_draws"]  # fmt: skip
    keep = by.draw.astype(str).isin(["-1", "across_draws"])
    L = [
        f"# DTW experiment {summary['experiment']}: Q2 cutoff ({summary['target']})",
        "",
        "Analysis rules: `docs/experiments/dtw-v1.md` F4, H1–H7 (DTW follow-ups such as "
        "dtw-v1t.md keep them unchanged). Tables only; no interpretation.",
        "",
        "## Runs",
        "",
        md_table(pd.DataFrame(
            [(k, v) for k, v in summary["runs"].items() if k != "by_selector"]
            + [(f"runs: {k}", v) for k, v in summary["runs"]["by_selector"].items()],
            columns=["item", "value"],
        )),
        "",
        "## Cutoff rule F4, overall (primary)",
        "",
        rule_table("primary"),
        "",
        "## Cutoff rule F4, COVID excluded (secondary)",
        "",
        rule_table("secondary"),
        "",
        "Rules: " + "; ".join(f"{k}: {v}" for k, v in summary["rules"].items()) + ".",
        "",
    ]  # fmt: skip
    for period in PERIODS:
        t = by[(by.period == period) & keep][cols]
        L += [f"## RMSE by selector and k: {period}", "", md_table(t, 5), ""]
    L += [
        "Random-k rows are summaries across draws (`draw` = across_draws): mean, sd, 10th and "
        "90th percentile of the draws' mean RMSE. Per-draw rows are in `by_selector_k.csv`.",
        "",
        "## DM tests (HLN; Holm within family and period)",
        "",
        md_table(dm, 4),
        "",
    ]
    if missing:
        L += [f"## Missing predictions ({len(missing)} runs)", "", ", ".join(missing[:50]), ""]
    return "\n".join(L)
