"""Generate the INDPRO pilot's selection artifacts and freeze its shared run plan."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from fredpipe.build.basicts_dataset import extra_columns
from fredpipe.config import RunSpec, load_config
from fredpipe.data.load import load_metadata, load_vintage
from fredpipe.data.panel import build_panel, save_prepared
from fredpipe.pipeline import Plan, plan_experiment
from fredpipe.selection import get_selector
from fredpipe.selection.cache import SelectionCache, selector_source_hash
from fredpipe.stages import compute_selection
from fredpipe.utils.hashing import to_jsonable

CONFIG = Path("configs/experiments/instance_space_indpro_pilot.yaml")
EXPECTED_FITS = {
    "target_only": 5,
    "instance_near": 5,
    "instance_coverage": 5,
    "correlation": 5,
    "random_k": 100,
}


def verify_plan(plan: Plan) -> None:
    runs = plan.runs
    if "missing" in (plan.vintage_sha, plan.metadata_sha):
        raise ValueError("require real data and metadata checksums")
    if len(runs) != 120 or plan.table.groupby("selector").size().to_dict() != EXPECTED_FITS:
        raise ValueError("unexpected run counts")
    if len({run.run_id for run in runs}) != len(runs):
        raise ValueError("duplicate run IDs")
    if plan.cfg.selection.cutoff.type != "top_k":
        raise ValueError("the pilot requires top_k")
    for name in EXPECTED_FITS:
        condition = [run for run in runs if run.selector == name]
        draws = range(20) if name == "random_k" else (None,)
        expected = {(draw, seed) for draw in draws for seed in range(5)}
        if {(run.draw, run.seed) for run in condition} != expected:
            raise ValueError(f"incorrect draws or seeds for {name}")
        kind, k = ("subset", None) if name == "target_only" else ("ranking", 5)
        for run in condition:
            if (run.target, run.model, run.input_len) != ("INDPRO", "DLinear", 12):
                raise ValueError("unexpected target, model or input length")
            if (run.kind, run.k) != (kind, k):
                raise ValueError(f"unexpected selection kind or cutoff for {name}")
            if run.selection_seed != (0 if run.draw is None else run.draw):
                raise ValueError(f"unexpected selection seed for {run.selection_label}")
            if run.resolved["dataset"]["role"] != "pooled" or run.resolved["dataset"][
                "horizons"
            ] != [1]:
                raise ValueError("unexpected forecasting task")
            if run.resolved["model"]["params"].get("individual", False):
                raise ValueError("the pilot requires shared DLinear weights")
    if (plan.cfg.training.epochs, plan.cfg.training.patience) != (300, 30):
        raise ValueError("shared training budget changed; review before proceeding")


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(to_jsonable(data), indent=2, allow_nan=False) + "\n")


def main() -> None:
    started = time.perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if branch != "jayden-instancespace" or dirty:
        raise RuntimeError("commit reviewed additions on jayden-instancespace before preflight")

    cfg = load_config(CONFIG)
    plan = plan_experiment(cfg, require_data=True)
    verify_plan(plan)
    out = Path("outputs/preflight") / cfg.name
    out.mkdir(parents=True, exist_ok=False)
    plan.table.to_csv(out / "run_list.csv", index=False)
    write_json(out / "resolved_runs.json", {run.run_id: run.resolved for run in plan.runs})

    vintage = load_vintage(cfg.data.vintage_path)
    if vintage.sha256 != plan.vintage_sha:
        raise RuntimeError("vintage changed during preparation")
    panel, manifest = build_panel(
        vintage, load_metadata(cfg.data.metadata_path), cfg.data, cfg.cleaning, "INDPRO"
    )
    # The shared prepared output includes later rows. Selection receives only the truncated view.
    save_prepared(panel, manifest, out / "prepared" / "INDPRO")
    cache = SelectionCache(out / "cache")
    representatives: dict[str, RunSpec] = {}
    for run in plan.runs:
        representatives.setdefault(run.selection_label, run)

    memberships = {}
    for label, run in representatives.items():
        outcome, _ = compute_selection(
            cfg,
            selector_name=run.selector,
            selector_params=run.selector_params,
            selection_seed=run.selection_seed,
            draw=run.draw,
            panel=panel,
            vintage_sha=vintage.sha256,
            cache=cache,
        )
        members = extra_columns(outcome.result, cfg.selection.cutoff, run.k)
        if members is None or len(members) != (0 if run.selector == "target_only" else 5):
            raise ValueError(f"invalid pilot membership for {label}")
        memberships[label] = members
        dest = out / "selection" / run.target / label
        dest.mkdir(parents=True)
        write_json(dest / "result.json", outcome.result.to_dict())
        outcome.selector.save_artifacts(outcome.inp, outcome.result, dest / "artifacts")
        print(label, members)

    write_json(out / "memberships.json", memberships)
    write_json(
        out / "selected_overlaps.json",
        {
            a: {b: sorted(set(x) & set(y)) for b, y in memberships.items()}
            for a, x in memberships.items()
        },
    )
    write_json(
        out / "group_composition.json",
        {
            label: panel.metadata.loc[members, "group_name"].value_counts().to_dict()
            for label, members in memberships.items()
        },
    )
    write_json(
        out / "provenance.json",
        {
            "revision": revision,
            "branch": branch,
            "dirty": False,
            "vintage_sha256": plan.vintage_sha,
            "metadata_sha256": plan.metadata_sha,
            "selector_source_sha256": {
                name: selector_source_hash(get_selector(name)) for name in EXPECTED_FITS
            },
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "versions": {
                package: version(package)
                for package in (
                    "fredpipe",
                    "basicts",
                    "torch",
                    "numpy",
                    "pandas",
                    "scipy",
                    "statsmodels",
                    "scikit-learn",
                    "matplotlib",
                    "pyarrow",
                    "pyyaml",
                )
            },
            "elapsed_seconds": time.perf_counter() - started,
            "max_epochs_across_fits": len(plan.runs) * cfg.training.epochs,
            "random_fits": EXPECTED_FITS["random_k"],
            "prior_test_inspection": "unknown",
            "test_results_read": False,
        },
    )
    print(f"{len(plan.runs)} planned fits verified; selection-only outputs: {out}")


if __name__ == "__main__":
    main()
