"""DTW experiment v1, Q1: do DTW-close series share a FRED-MD group? (docs/experiments/dtw-v1.md)

Builds the full pairwise DTW and correlation distance matrices over every series that survives
cleaning (training months only), tests their alignment with the FRED-MD groups and with tcode
trend types by label permutation, and writes tables, plots and dtw_q1_summary.md. No training.

Usage:
    python scripts/q1_group_alignment.py <experiment.yaml> [--n-perm 10000] [--ks 5 10 20]
        [--seed 0] [--out outputs/analysis/dtw/q1/<name>]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fredpipe.analysis.q1 import DEFAULT_KS, DEFAULT_N_PERM, DEFAULT_SEED, SUMMARY_NAME, run_q1
from fredpipe.config import load_config


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run Q1 and print where the summary is."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("experiment", help="experiment YAML (data, cleaning and dtw params are used)")
    ap.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM, help="label permutations (E3)")
    ap.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=list(DEFAULT_KS),
        help="neighbourhood sizes for own-group enrichment (E2)",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="permutation seed")
    ap.add_argument(
        "--out", default=None, help="output folder (default outputs/analysis/dtw/q1/<name>)"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = Path(
        args.out or Path("outputs") / "analysis" / "dtw" / "q1" / load_config(args.experiment).name
    )
    m = run_q1(args.experiment, out, n_perm=args.n_perm, ks=args.ks, seed=args.seed)
    print(f"Q1: {m['n_series']} series, {m['n_perm']} permutations, {m['elapsed_seconds']} s")
    print(f"summary: {out / SUMMARY_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
