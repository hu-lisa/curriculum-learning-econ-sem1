"""DTW experiment v1 vs v1t: DTW on levels vs the transformed view (docs/experiments/dtw-v1t.md).

EXPLORATORY: puts the two experiments' existing outputs side by side (ranking overlaps, RMSE
curves, F4 quantities); trains nothing and makes no new significance claims.

Usage:
    python scripts/dtw_view_comparison.py --v1 dtw_v1_q2_indpro --v1t dtw_v1t_q2_indpro
        [--outputs outputs] [--out outputs/analysis/dtw/view_comparison/dtw_v1_vs_v1t]
        [--v1-q2 DIR] [--v1t-q2 DIR]

--v1 / --v1t name folders under <outputs>/runs. Their Q2 analysis folders default to
<outputs>/analysis/dtw/q2/<name>; pass --v1-q2 / --v1t-q2 when a folder has another name.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from fredpipe.analysis.view_comparison import SUMMARY_NAME, run_view_comparison


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run the comparison and print where the summary is."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--v1", required=True, help="v1 run folder name (DTW on levels)")
    ap.add_argument("--v1t", required=True, help="v1t run folder name (DTW on transformed view)")
    ap.add_argument("--outputs", default="outputs", help="outputs root (default: outputs)")
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--v1-q2", default=None, help="v1 Q2 analysis folder")
    ap.add_argument("--v1t-q2", default=None, help="v1t Q2 analysis folder")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = Path(
        args.out or Path(args.outputs) / "analysis" / "dtw" / "view_comparison" / "dtw_v1_vs_v1t"
    )
    run_view_comparison(args.v1, args.v1t, args.outputs, out, args.v1_q2, args.v1t_q2)
    print(f"summary: {out / SUMMARY_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
