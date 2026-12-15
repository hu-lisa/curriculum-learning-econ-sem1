"""Write training-period AR selection tables and compare the proposed auxiliary pools."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.config import ExperimentConfig, load_config
from fredpipe.data.load import load_metadata, load_vintage
from fredpipe.data.panel import build_panel
from fredpipe.selection import get_selector, make_selection_input
from fredpipe.selection.base import SelectionInput, validate_result

_AR_SELECTORS = ("ar_sharing", "ar_shared_slopes")


def inspect_target(cfg: ExperimentConfig, inp: SelectionInput, k: int, out: Path) -> None:
    """Export candidate scores, one row per pool, and the candidate eligibility audit."""
    out.mkdir(exist_ok=True, parents=True)
    pools = []
    summary = {}
    eligible = pd.DataFrame(index=pd.Index(sorted(inp.candidates), name="mnemonic"))
    for name in (*_AR_SELECTORS, "correlation"):
        selector = get_selector(name)(**cfg.selection.params_for(name))
        result = selector.select(inp)
        validate_result(result, inp, selector)
        pools.append((name, None, result.selected[:k]))
        eligible[name] = eligible.index.isin(result.selected)
        if name in _AR_SELECTORS:
            selector.save_artifacts(inp, result, out / name)
            scores = result.diagnostics["candidates"]
            summary[name] = {
                "n_scored_months": result.diagnostics["n_scored_months"],
                "n_scored_candidates": len(scores),
                "n_positive_vs_ar": result.diagnostics["n_positive"],
                "n_positive_vs_ridge": sum(
                    (r["gain_vs_ridge_pct"] or 0) > 0 for r in scores.values()
                ),
                "baselines": result.diagnostics["baselines"],
            }
    eligible["eligible_for_both_ar_modes"] = eligible[list(_AR_SELECTORS)].all(axis=1)
    eligible.to_csv(out / "eligibility.csv")
    summary["n_common_candidates"] = int(eligible["eligible_for_both_ar_modes"].sum())
    summary["same_candidate_pool"] = bool(eligible["eligible_for_both_ar_modes"].all())
    summary["ar_pool_overlap"] = sorted(set(pools[0][2]) & set(pools[1][2]))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    random = get_selector("random_k")(**cfg.selection.params_for("random_k"))
    for draw in range(random.params["n_draws"]):
        pools.append(("random_k", draw, random.select(replace(inp, seed=draw)).selected[:k]))

    frame = inp.transformed[inp.candidates]
    corr = frame.corr().abs()
    rho1 = frame.apply(pd.Series.autocorr)
    rows = []
    for method, draw, names in pools:
        pairs = corr.loc[names, names].to_numpy()[np.triu_indices(len(names), 1)]
        groups = inp.metadata.loc[names, "group_name"].value_counts()
        rows.append(
            {
                "selector": method,
                "draw": draw,
                "k": len(names),
                "series": ", ".join(names),
                "groups": json.dumps(groups.to_dict(), sort_keys=True),
                "mean_autocorr_lag1": rho1.loc[names].mean(),
                "mean_abs_autocorr_lag1": rho1.loc[names].abs().mean(),
                "mean_abs_correlation": float(np.nanmean(pairs))
                if np.isfinite(pairs).any()
                else None,
                "max_abs_correlation": float(np.nanmax(pairs))
                if np.isfinite(pairs).any()
                else None,
            }
        )
    pd.DataFrame(rows).to_csv(out / "pools.csv", index=False)
    print(
        f"{inp.target}: {summary['n_common_candidates']}/{len(inp.candidates)} common AR candidates"
    )
    print(f"Selection diagnostics written to {out}")
    if not summary["same_candidate_pool"]:
        print("The eligibility table identifies the common candidate pool for a matched pilot.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="fredpipe experiment YAML")
    parser.add_argument("--out", type=Path, required=True, help="directory for the diagnostics")
    parser.add_argument("--k", type=int, default=5, help="number of auxiliaries per pool")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be positive")
    cfg = load_config(args.experiment)
    vintage = load_vintage(cfg.data.vintage_path)
    metadata = load_metadata(cfg.data.metadata_path)
    for target in cfg.data.targets:
        panel, _ = build_panel(vintage, metadata, cfg.data, cfg.cleaning, target)
        inspect_target(cfg, make_selection_input(panel), args.k, args.out / target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
