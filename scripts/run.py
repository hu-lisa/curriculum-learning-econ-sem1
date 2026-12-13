"""Run an experiment.

Usage:
    python scripts/run.py <experiment.yaml> [--dry-run] [--only-prepare] [--force] [--outputs DIR]
"""

from __future__ import annotations

import argparse
import sys

from fredpipe.config import ConfigError
from fredpipe.pipeline import run_experiment


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the experiment. Returns a process exit code."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("config", help="experiment YAML, e.g. configs/experiments/smoke_test.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print the run list and exit")
    ap.add_argument(
        "--only-prepare", action="store_true", help="stop after data prep and benchmarks"
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="re-run runs that already have metrics.json and recompute cached selections",
    )
    ap.add_argument("--outputs", default="outputs", help="outputs root (default: outputs)")
    args = ap.parse_args(argv)
    try:
        summary = run_experiment(
            args.config,
            dry_run=args.dry_run,
            only_prepare=args.only_prepare,
            force=args.force,
            outputs_root=args.outputs,
        )
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if not args.dry_run:
        print(
            f"done: {len(summary.completed)} run(s) completed, "
            f"{len(summary.skipped_existing)} skipped (metrics.json exists; use --force), "
            f"{len(summary.skipped_invalid)} skipped (k longer than ranking)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
