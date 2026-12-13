"""Shared test fixtures: toy selectors and a synthetic FRED-MD-like panel / vintage CSV."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import toy_selectors  # noqa: E402,F401  (registers toy_rank, toy_random, example_pc1)

# Real FRED-MD mnemonics (so metadata groups resolve) with their usual tcodes.
SYNTH_SERIES: dict[str, int] = {
    "INDPRO": 5,
    "IPFINAL": 5,
    "IPCONGD": 5,
    "IPMAT": 5,
    "CUMFNS": 2,
    "RPI": 5,
    "PAYEMS": 5,
    "UNRATE": 2,
    "CE16OV": 5,
    "USGOOD": 5,
    "MANEMP": 5,
    "AWHMAN": 1,
    "HOUST": 4,
    "PERMIT": 4,
    "HOUSTS": 4,
    "RETAILx": 5,
    "AMDMNOx": 5,
    "BUSINVx": 5,
    "M2SL": 6,
    "BUSLOANS": 6,
    "NONREVSL": 6,
    "FEDFUNDS": 2,
    "GS10": 2,
    "T10YFFM": 1,
    "EXJPUSx": 5,
    "CPIAUCSL": 6,
    "PCEPI": 6,
    "OILPRICEx": 6,
    "S&P 500": 5,
    "VIXCLSx": 1,
}


def make_synthetic_levels(
    start: str = "1959-01", end: str = "2024-12", seed: int = 0
) -> pd.DataFrame:
    """Level series that look roughly like FRED-MD: trending positive indices, rates, spreads.

    A common factor drives most series with different leads/lags, so similarity is non-trivial.
    """
    rng = np.random.default_rng(seed)
    idx = pd.period_range(start, end, freq="M")
    n = len(idx)
    factor = np.cumsum(rng.normal(0, 1, n)) * 0.01
    out = {}
    for j, (m, tc) in enumerate(SYNTH_SERIES.items()):
        lag = (j % 7) - 3
        f = np.roll(factor, lag)
        noise = rng.normal(0, 0.004 + 0.001 * (j % 5), n)
        if tc in (4, 5, 6):
            growth = 0.002 + 0.5 * np.diff(np.r_[0, f]) * (1 + j % 3) + noise
            if tc == 6:
                growth = (
                    0.003 + 0.2 * np.diff(np.r_[0, f]) + 0.001 * np.cumsum(rng.normal(0, 0.05, n))
                )
            out[m] = 100.0 * np.exp(np.cumsum(growth))
        elif tc == 2:
            out[m] = 5.0 + 20 * f + np.cumsum(rng.normal(0, 0.05, n))
        else:  # tc 1: stationary in levels, may be negative (spreads)
            out[m] = 0.5 * np.sin(np.arange(n) / 20.0) + 10 * f + rng.normal(0, 0.2, n) - 0.3
    df = pd.DataFrame(out, index=idx)
    # a few realistic missing values: one late starter, one gap
    df.iloc[:30, df.columns.get_loc("AMDMNOx")] = np.nan
    df.iloc[100:102, df.columns.get_loc("NONREVSL")] = np.nan
    return df


def write_vintage_csv(
    path: Path, levels: pd.DataFrame, tcodes: dict[str, int] | None = None
) -> Path:
    """Write ``levels`` in the McCracken–Ng CSV layout (header, Transform: row, M/D/YYYY dates)."""
    tcodes = tcodes or SYNTH_SERIES
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("sasdate," + ",".join(levels.columns) + "\n")
        f.write("Transform:," + ",".join(str(tcodes[c]) for c in levels.columns) + "\n")
        for p, row in levels.iterrows():
            vals = ["" if pd.isna(v) else repr(float(v)) for v in row]
            f.write(f"{p.month}/1/{p.year}," + ",".join(vals) + "\n")
    return path


@pytest.fixture(scope="session")
def synth_levels() -> pd.DataFrame:
    return make_synthetic_levels()


@pytest.fixture(scope="session")
def synth_vintage(tmp_path_factory, synth_levels) -> Path:
    return write_vintage_csv(tmp_path_factory.mktemp("raw") / "fred-md-2099-01.csv", synth_levels)
