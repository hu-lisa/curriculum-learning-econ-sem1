"""Experiment orchestration: the flow in README §5, steps 1–8.

``scripts/run.py`` is a thin command-line wrapper around :func:`run_experiment`.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from fredpipe.config import (
    ExperimentConfig,
    RunSpec,
    expand_runs,
    load_config,
    needs_selection_sizes,
    run_table,
)
from fredpipe.utils.hashing import sha256_file
from fredpipe.utils.misc import get_logger

log = get_logger("pipeline")

MISSING_SHA = "missing"


@dataclass
class Plan:
    """The expanded run list plus the checksums it was hashed with."""

    cfg: ExperimentConfig
    runs: list[RunSpec]
    vintage_sha: str
    metadata_sha: str

    @property
    def table(self) -> pd.DataFrame:
        return run_table(self.runs)


@dataclass
class ExperimentSummary:
    """What :func:`run_experiment` did."""

    plan: Plan
    exp_dir: Path
    completed: list[str] = field(default_factory=list)
    skipped_existing: list[str] = field(default_factory=list)
    skipped_invalid: list[str] = field(default_factory=list)


def plan_experiment(
    cfg: ExperimentConfig, require_data: bool = True, outputs_root: str | Path = "outputs"
) -> Plan:
    """Checksum the inputs and expand the sweep. With ``require_data=False`` a missing vintage is
    allowed (dry run): run ids then carry the provisional checksum ``"missing"``.

    When random_k is swept next to subset or derived selectors, those selections are computed
    (or read from the selection cache under ``outputs_root``) to learn their sizes, because the
    planner adds random-k runs at each of those sizes.
    """
    vpath, mpath = cfg.data.vintage_path, cfg.data.metadata_path
    if vpath.exists():
        vsha = sha256_file(vpath)
    elif require_data:
        raise FileNotFoundError(f"vintage not found: {vpath} (see data/raw/README.md)")
    else:
        log.warning("vintage %s not found: run ids below are provisional", vpath)
        vsha = MISSING_SHA
    msha = sha256_file(mpath) if mpath.exists() else MISSING_SHA
    sizes = None
    if needs_selection_sizes(cfg):
        if vsha == MISSING_SHA:
            log.warning("vintage missing: random-k runs at subset/derived sizes are not listed")
        else:
            from fredpipe import stages
            from fredpipe.data.load import load_metadata, load_vintage
            from fredpipe.selection.cache import SelectionCache

            sizes = stages.selection_sizes(
                cfg,
                load_vintage(vpath),
                load_metadata(mpath),
                SelectionCache(Path(outputs_root) / "cache" / "selection"),
            )
    runs = expand_runs(cfg, vsha, msha, selection_sizes=sizes)
    return Plan(cfg=cfg, runs=runs, vintage_sha=vsha, metadata_sha=msha)


def format_run_table(plan: Plan) -> str:
    """Human-readable run list with counts (printed by ``--dry-run``)."""
    t = plan.table
    lines = [t.to_string(index=False, max_colwidth=70)] if len(t) else ["(no runs)"]
    lines.append("")
    by = t.groupby(["target", "selector", "kind"], dropna=False).size().reset_index(name="runs")
    lines.append(by.to_string(index=False))
    notes = sorted({n for n in t["note"] if n})
    for n in notes:
        lines.append(f"note: {n}")
    lines.append(f"\nexperiment '{plan.cfg.name}': {len(t)} runs")
    return "\n".join(lines)


def run_experiment(
    config_path: str | Path,
    *,
    dry_run: bool = False,
    only_prepare: bool = False,
    force: bool = False,
    outputs_root: str | Path = "outputs",
    config_overrides: ExperimentConfig | None = None,
) -> ExperimentSummary:
    """Run an experiment end to end (README §5).

    Args:
        config_path: experiment YAML (merged over configs/defaults.yaml).
        dry_run: only print and return the run list.
        only_prepare: stop after data preparation and benchmarks.
        force: re-run runs that already have metrics.json and recompute selections instead of
            reading them from the selection cache.
        outputs_root: root of the outputs/ tree (SPEC.md §5).
        config_overrides: an already-loaded config to use instead of reading ``config_path``.
    """
    cfg = config_overrides or load_config(config_path)
    plan = plan_experiment(cfg, require_data=not dry_run, outputs_root=outputs_root)
    print(format_run_table(plan))
    exp_dir = Path(outputs_root) / "runs" / cfg.name
    summary = ExperimentSummary(plan=plan, exp_dir=exp_dir)
    if dry_run:
        return summary

    from fredpipe import stages

    exp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, exp_dir / "experiment.yaml")
    plan.table.to_csv(exp_dir / "run_list.csv", index=False)
    return stages.execute(
        plan, summary, outputs_root=Path(outputs_root), only_prepare=only_prepare, force=force
    )
