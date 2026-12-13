"""Date-based splits (F6). Ratios are converted to dates in :mod:`fredpipe.config`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEGMENTS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitDates:
    """Inclusive (first, last) month of each split. Contiguous: val starts the month after train."""

    train: tuple[pd.Period, pd.Period]
    val: tuple[pd.Period, pd.Period]
    test: tuple[pd.Period, pd.Period]

    @classmethod
    def from_ends(
        cls, start: pd.Period, train_end: pd.Period, val_end: pd.Period, end: pd.Period
    ) -> SplitDates:
        """Build splits from the four config dates; checks ordering."""
        if not (start <= train_end < val_end < end):
            raise ValueError(f"bad split dates: {start}, {train_end}, {val_end}, {end}")
        return cls(train=(start, train_end), val=(train_end + 1, val_end), test=(val_end + 1, end))

    def segment(self, name: str) -> tuple[pd.Period, pd.Period]:
        """(first, last) month of split ``name``."""
        return getattr(self, name)

    def to_dict(self) -> dict[str, list[str]]:
        """JSON-ready ``{"train": ["YYYY-MM", "YYYY-MM"], ...}``."""
        return {s: [str(a), str(b)] for s, (a, b) in ((s, self.segment(s)) for s in SEGMENTS)}


def segment_labels(index: pd.PeriodIndex, split: SplitDates) -> pd.Series:
    """Label each month ``train``, ``val``, ``test`` or ``out`` (outside the panel window)."""
    lab = np.full(len(index), "out", dtype=object)
    for s in SEGMENTS:
        a, b = split.segment(s)
        lab[(index >= a) & (index <= b)] = s
    return pd.Series(lab, index=index, name="segment")


def segment_mask(index: pd.PeriodIndex, split: SplitDates, name: str) -> np.ndarray:
    """Boolean mask of the months in split ``name``."""
    a, b = split.segment(name)
    return np.asarray((index >= a) & (index <= b))
