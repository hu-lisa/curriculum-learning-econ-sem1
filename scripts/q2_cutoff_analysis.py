"""DTW experiment v1, Q2: cutoff in k, DM comparisons (docs/experiments/dtw-v1.md, F4, H1–H7).

Reads only the runs in outputs/runs/<experiment>/run_list.csv and their predictions.csv, and
writes by_selector_k.csv, dm_tests.csv, cutoff_summary.json, rmse_vs_k.png and
dtw_q2_summary.md. No training. Run it after the sweep has finished.

Usage:
    python scripts/q2_cutoff_analysis.py <experiment_name> [--outputs outputs]
        [--out outputs/analysis/dtw/q2/<name>]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fredpipe.analysis.cutoff import SUMMARY_NAME, run_q2


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run Q2 and print where the summary is."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("experiment", help="experiment name (the YAML's `name`)")
    ap.add_argument("--outputs", default="outputs", help="outputs root (default: outputs)")
    ap.add_argument(
        "--out", default=None, help="output folder (default <outputs>/analysis/dtw/q2/<name>)"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = Path(args.out or Path(args.outputs) / "analysis" / "dtw" / "q2" / args.experiment)
    s = run_q2(args.experiment, args.outputs, out)
    r = s["runs"]
    print(f"Q2: {r['with_predictions']} of {r['in_run_list']} runs have predictions")
    print(f"summary: {out / SUMMARY_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
