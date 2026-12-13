"""Write the report for an experiment.

Usage:
    python scripts/report.py <experiment_name> [--outputs DIR]
"""

from __future__ import annotations

import argparse
import sys

from fredpipe.report.report import build_report


def main(argv: list[str] | None = None) -> int:
    """Build outputs/reports/<experiment>/ from outputs/results/results.parquet."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("experiment", help="experiment name (the YAML's `name`)")
    ap.add_argument("--outputs", default="outputs", help="outputs root (default: outputs)")
    args = ap.parse_args(argv)
    out = build_report(args.experiment, args.outputs)
    print(f"report written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
