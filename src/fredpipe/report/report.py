"""Experiment report (F47): summary table, error-vs-k plot and group-mix plot per target.

Writes ``outputs/reports/<experiment>/``:

- ``summary_by_selector_k.csv``: mean ± sd over seeds (and draws) per target × selector × k;
- ``error_vs_k_<target>.png``: ranking selectors as lines, random-k mean with a 10–90% band
  over draws, subset/derived results as points at their size, AR as a horizontal line;
- ``group_mix_<target>.png``: FRED-MD group shares of each selection vs the candidate pool.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.evaluate.results_table import read_results
from fredpipe.report.plots import plot_error_vs_k, plot_group_mix
from fredpipe.utils.misc import get_logger

log = get_logger("report")
METRICS = ["rmse", "mae", "mase", "rel_rmse_ar", "rmse_recession", "rmse_expansion", "dm_pvalue"]
RANDOM = "random_k"


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and sd over seeds and draws per (target, selector, kind, k)."""
    keys = ["target", "selector", "selection_kind", "k"]
    g = df.groupby(keys, dropna=False)
    out = g.size().rename("n_runs").to_frame()
    out["n_seeds"] = g["seed"].nunique()
    out["n_draws"] = g["draw"].nunique()
    for m in METRICS:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std(ddof=1)
    out["rmse_mean_sd"] = [
        f"{a:.5g} ± {b:.2g}" if b == b else f"{a:.5g}"
        for a, b in zip(out["rmse_mean"], out["rmse_sd"], strict=True)
    ]
    return out.reset_index().sort_values(keys).reset_index(drop=True)


def random_band(df: pd.DataFrame) -> pd.DataFrame | None:
    """Random-k mean and 10–90% band over draws (each draw first averaged over seeds)."""
    r = df[df["selector"] == RANDOM]
    if r.empty:
        return None
    per_draw = r.groupby(["k", "draw"])["rmse"].mean().reset_index()
    b = per_draw.groupby("k")["rmse"].agg(
        mean="mean", q10=lambda s: s.quantile(0.10), q90=lambda s: s.quantile(0.90)
    )
    return b.reset_index().sort_values("k")


def _ar_rmse(exp_dir: Path, target: str) -> float | None:
    p = exp_dir / "benchmarks" / target / "metrics.json"
    if not p.exists():
        return None
    return float(json.loads(p.read_text())["ar"]["overall"]["rmse"])


def group_shares(exp_dir: Path, target: str) -> pd.DataFrame | None:
    """One row per bar: each non-random selection (rankings at every k in group_report.csv,
    subsets once) plus the candidate pool, i.e. the random expectation."""
    sel_root = exp_dir / "selection" / target
    if not sel_root.exists():
        return None
    rows: dict[str, dict[int, float]] = {}
    pool: dict[int, float] | None = None
    for d in sorted(p for p in sel_root.iterdir() if p.is_dir()):
        gr_path = d / "group_report.csv"
        if not gr_path.exists():
            continue
        gr = pd.read_csv(gr_path)
        gcols = [c for c in gr.columns if c.startswith("group_")]
        ecols = [c for c in gr.columns if c.startswith("exp_group_")]
        if pool is None and len(gr) and gr["k"].iloc[-1] > 0:
            last = gr.iloc[-1]
            pool = {int(c.split("_")[-1]): float(last[c]) / float(last["k"]) for c in ecols}
        if d.name.startswith(RANDOM):
            continue
        kind = json.loads((d / "diagnostics.json").read_text())["kind"]
        n_pool = int(round(sum(float(gr.iloc[-1][c]) for c in ecols))) if len(gr) else 0
        for _, r in gr.iterrows():
            if r["k"] <= 0 or (kind == "ranking" and int(r["k"]) >= n_pool):
                continue  # the whole ranking is the candidate pool by definition
            label = (
                f"{d.name}, k={int(r['k'])}" if kind == "ranking" else f"{d.name} (n={int(r['k'])})"
            )
            rows[label] = {int(c.split("_")[-1]): float(r[c]) / float(r["k"]) for c in gcols}
    if pool is not None:
        rows["candidate pool (random expectation)"] = pool
    if not rows:
        return None
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)


def build_report(experiment: str, outputs_root: str | Path = "outputs") -> Path:
    """Write the report folder for ``experiment``; returns its path."""
    root = Path(outputs_root)
    df = read_results(root / "results" / "results.parquet", experiment)
    if df.empty:
        raise ValueError(
            f"no results for experiment {experiment!r} in {root / 'results' / 'results.parquet'}"
        )
    out = root / "reports" / experiment
    out.mkdir(parents=True, exist_ok=True)
    exp_dir = root / "runs" / experiment
    summary_table(df).to_csv(out / "summary_by_selector_k.csv", index=False)

    for target, dt in df.groupby("target"):
        lines: dict[str, pd.DataFrame] = {}
        points: dict[str, tuple[float, float, float]] = {}
        for sel, ds in dt.groupby("selector", sort=False):
            if sel == RANDOM:
                continue
            agg = ds.groupby("k")["rmse"].agg(mean="mean", sd="std").reset_index().sort_values("k")
            if ds["selection_kind"].iloc[0] == "ranking":
                lines[sel] = agg
            else:
                points[f"{sel} ({ds['selection_kind'].iloc[0]})"] = (
                    float(agg["k"].iloc[0]),
                    float(agg["mean"].iloc[0]),
                    float(agg["sd"].iloc[0]) if len(ds) > 1 else np.nan,
                )
        plot_error_vs_k(
            lines,
            points,
            random_band(dt),
            _ar_rmse(exp_dir, target),
            target=target,
            path_out=out / f"error_vs_k_{target}.png",
        )
        shares = group_shares(exp_dir, target)
        if shares is not None:
            plot_group_mix(shares, target=target, path_out=out / f"group_mix_{target}.png")
        else:
            log.warning("%s: no group reports found; group_mix plot skipped", target)
    log.info("report written to %s", out)
    return out
