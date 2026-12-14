"""Plain markdown tables for the analysis summaries (no extra dependency)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _cell(v, digits: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 10 ** -(digits - 1) or abs(v) >= 1e6):
            return f"{v:.{digits - 1}e}"
        return f"{v:.{digits}f}"
    return str(v).replace("|", "\\|")


def md_table(df: pd.DataFrame, digits: int = 4, index: bool = False) -> str:
    """``df`` as a GitHub markdown table; floats get ``digits`` decimals, NaN is blank."""
    if index:
        df = df.reset_index()
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = [
        "| " + " | ".join(_cell(v, digits) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([head, sep, *body])
