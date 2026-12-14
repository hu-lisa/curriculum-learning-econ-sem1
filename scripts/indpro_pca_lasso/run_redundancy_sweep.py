"""Compare the original INDPRO auxiliary pool with six correlation caps."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from pca_decomposition import _select_ranked_series, load_fredmd_vintage, score_auxiliary_series


HERE = Path(__file__).resolve().parent
CORRELATION_CAPS = (0.90, 0.80, 0.70, 0.60, 0.50, 0.40)
ERROR_METRICS = ("validation_mse", "validation_mae", "test_mse", "test_mae")


def select_capped_pool(
    ranked_candidates: list[str], absolute_corr: pd.DataFrame, cap: float, size: int
) -> list[str]:
    """Accept a candidate if it stays within the cap against every accepted series."""
    accepted = []
    for candidate in ranked_candidates:
        if (absolute_corr.loc[candidate, accepted] <= cap + 1e-12).all():
            accepted.append(candidate)
            if len(accepted) == size:
                break
    return accepted


def pool_diagnostics(
    pool: list[str], absolute_corr: pd.DataFrame, scores: pd.DataFrame, anchors: list[str]
) -> dict:
    block = absolute_corr.loc[pool, pool].to_numpy()
    pairs = block[np.triu_indices(len(pool), k=1)]
    return {
        "series_count": len(pool),
        "lasso_picks_retained": [name for name in anchors if name in pool],
        "mean_absolute_correlation": float(pairs.mean()) if len(pairs) else None,
        "max_absolute_correlation": float(pairs.max()) if len(pairs) else None,
        "mean_common_score": float(scores.loc[pool, "common_score"].mean()) if pool else None,
    }


def build_sweep(csv_path: Path, benchmark: dict) -> tuple[dict, pd.DataFrame]:
    protocol = benchmark["protocol"]
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != protocol["dataset"]["sha256"]:
        raise ValueError("The FRED-MD file does not match the saved benchmark checksum.")

    scoring = score_auxiliary_series(
        csv_path, protocol["target"],
        train_start=protocol["train_start"], train_end=protocol["train_end"],
        horizons=tuple(protocol["scoring_horizons"]), cv_splits=protocol["cv_splits"],
    )
    counts = protocol["selection_counts_requested"]
    selection = _select_ranked_series(
        scoring.scores, counts["common"], counts["idiosyncratic"], counts["both"]
    )
    original = selection.series
    size = protocol["pool_size"]
    if len(original) != size or any(
        [row["auxiliary_series"] for row in run["results"] if row["condition"] == "selected"]
        != [original]
        for run in benchmark["runs"]
    ):
        raise ValueError("Recomputed PCA+LASSO selection differs from the saved unrestricted pool.")
    if len(selection.candidate_series) != protocol["dataset"]["eligible_auxiliaries"]:
        raise ValueError("Recomputed eligible series count differs from the saved benchmark.")

    ranked = scoring.scores.sort_index().sort_values("common_score", ascending=False, kind="stable")
    ranked = ranked.assign(common_rank=np.arange(1, len(ranked) + 1))
    anchors = (
        selection.selected.loc[selection.selected["selection_group"].isin(["both", "idiosyncratic"])]
        .sort_index().sort_values("idiosyncratic_score", ascending=False, kind="stable")
        .index.tolist()
    )
    priority = list(dict.fromkeys([*anchors, *ranked.index]))
    panel = load_fredmd_vintage(csv_path, through=protocol["train_end"])
    training = panel.loc[protocol["train_start"]:protocol["train_end"], ranked.index]
    if not np.isfinite(training.to_numpy()).all():
        raise ValueError("Every eligible series must be complete throughout the training window.")
    absolute_corr = training.corr().abs()

    conditions = [{
        "condition": "unrestricted", "correlation_cap": None, "status": "feasible",
        "auxiliary_series": original, "added": [], "removed": [],
        **pool_diagnostics(original, absolute_corr, ranked, anchors),
    }]
    for cap in CORRELATION_CAPS:
        pool = select_capped_pool(priority, absolute_corr, cap, size)
        conditions.append({
            "condition": f"cap_{round(100 * cap)}",
            "correlation_cap": cap,
            "status": "feasible" if len(pool) == size else "infeasible_under_ranked_selection",
            "auxiliary_series": pool,
            "added": [name for name in pool if name not in original],
            "removed": [name for name in original if name not in pool],
            **pool_diagnostics(pool, absolute_corr, ranked, anchors),
        })

    random_controls = []
    eligible = set(ranked.index)
    for run in benchmark["runs"]:
        (row,) = [row for row in run["results"] if row["condition"] == "random"]
        pool = row["auxiliary_series"]
        if len(pool) != size or len(set(pool)) != size or not set(pool) <= eligible:
            raise ValueError(f"Invalid saved random pool for seed {run['seed']}.")
        random_controls.append({
            "condition": "random", "seed": run["seed"], "status": "feasible",
            "correlation_cap": None, "auxiliary_series": pool,
            **pool_diagnostics(pool, absolute_corr, ranked, anchors),
        })
    plan = {
        "protocol": protocol,
        "training_months": len(training),
        "lasso_picks_in_priority_order": anchors,
        "lasso_pick_correlations": absolute_corr.loc[anchors, anchors].to_dict(),
        "conditions": conditions,
        "random_controls": random_controls,
    }
    return plan, ranked


def write_plan(output: Path, plan: dict, ranked: pd.DataFrame) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "sweep_pools.json").write_text(
        json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    ranked.to_csv(output / "candidate_scores.csv")
    rows = []
    for pool in plan["conditions"] + plan["random_controls"]:
        rows.append({
            "condition": pool["condition"], "seed": pool.get("seed", ""),
            "correlation_cap": pool["correlation_cap"] if pool["correlation_cap"] is not None else "",
            "status": pool["status"], "series_count": pool["series_count"],
            "lasso_picks_retained": ", ".join(pool["lasso_picks_retained"]),
            "mean_absolute_correlation": pool["mean_absolute_correlation"],
            "max_absolute_correlation": pool["max_absolute_correlation"],
            "mean_common_score": pool["mean_common_score"],
            "auxiliary_series": ", ".join(pool["auxiliary_series"]),
        })
    pd.DataFrame(rows).to_csv(output / "sweep_pools.csv", index=False)


def train_sweep(csv_path: Path, plan: dict, seeds: list[int], output: Path) -> None:
    import torch
    from basicts.models.PatchTST import PatchTSTConfig, PatchTSTForForecasting

    from basicts_auxiliary_run import compare_auxiliary_selection

    if version("basicts") != "1.1.0":
        raise ValueError("Use BasicTS 1.1.0 to match the saved benchmark.")
    torch.set_num_threads(1)
    p = plan["protocol"]
    base_pools = {
        condition["condition"]: condition["auxiliary_series"]
        for condition in plan["conditions"] if condition["status"] == "feasible"
    }
    random_pools = {row["seed"]: row["auxiliary_series"] for row in plan["random_controls"]}
    options = {
        field: p[field] for field in (
            "train_start", "train_end", "validation_end", "test_end", "lookback",
            "horizon", "target_updates", "auxiliary_updates", "batch_size",
        )
    }
    records = []
    with TemporaryDirectory(prefix="patchtst_runs_", dir=output) as run_dir:
        for seed in seeds:
            print(f"Training seed {seed} across {len(base_pools) + 1} pools", flush=True)
            results = compare_auxiliary_selection(
                csv_path, p["target"], **options, seed=seed,
                output_dir=Path(run_dir) / f"seed_{seed}",
                model=PatchTSTForForecasting, model_config=PatchTSTConfig(**p["model_config"]),
                auxiliary_pools={**base_pools, "random": random_pools[seed]},
            )
            records.extend(results.reset_index().assign(seed=seed).to_dict(orient="records"))

    result = {
        "protocol": p,
        "seeds": seeds,
        "environment": {"basicts": version("basicts"), "torch": str(torch.__version__), "device": "cpu"},
        "runs": records,
    }
    (output / "patchtst_sweep.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    frame = pd.DataFrame(records)
    baseline = frame.loc[frame["condition"] == "unrestricted"].set_index("seed")
    random = frame.loc[frame["condition"] == "random"].set_index("seed")
    summary = []
    for condition, rows in frame.groupby("condition", sort=False):
        matched = rows.set_index("seed")
        row = {"condition": condition, "seeds": len(matched)}
        for metric in ERROR_METRICS:
            row[metric] = matched[metric].mean()
            row[f"{metric}_wins_vs_unrestricted"] = int((matched[metric] < baseline[metric]).sum())
            row[f"{metric}_wins_vs_random"] = int((matched[metric] < random[metric]).sum())
        summary.append(row)
    pd.DataFrame(summary).to_csv(output / "patchtst_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "2026-09-md.csv")
    parser.add_argument("--benchmark", type=Path, default=HERE / "fredmd_patchtst_seed_comparison.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "threshold_sweep")
    parser.add_argument("--select-only", action="store_true", help="build pools without training PatchTST")
    parser.add_argument("--seeds", type=int, nargs="+", help="subset of saved seeds to train")
    args = parser.parse_args()

    try:
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
        plan, ranked = build_sweep(args.csv, benchmark)
        available = [control["seed"] for control in plan["random_controls"]]
        seeds = available if args.seeds is None else args.seeds
        if len(seeds) != len(set(seeds)) or not set(seeds) <= set(available):
            raise ValueError(f"Choose distinct seeds from {available}.")
        write_plan(args.output_dir, plan, ranked)
    except (OSError, ValueError, ModuleNotFoundError) as error:
        parser.error(str(error))
    for pool in plan["conditions"]:
        mean_corr = pool["mean_absolute_correlation"]
        mean_label = f"{mean_corr:.4f}" if mean_corr is not None else "n/a"
        print(
            f"{pool['condition']:13}  {pool['series_count']:2} series  "
            f"mean |r| = {mean_label}  {pool['status']}",
            flush=True,
        )
    if not args.select_only:
        try:
            train_sweep(args.csv, plan, seeds, args.output_dir)
        except ModuleNotFoundError as error:
            parser.error(
                f"Training requires PyTorch and BasicTS 1.1.0 with their dependencies. "
                f"Missing module {error.name!r}. The pool files are available in {args.output_dir}."
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
