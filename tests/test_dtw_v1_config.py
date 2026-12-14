"""DTW experiment v1: the Q2 config must match the frozen design (docs/experiments/dtw-v1.md).

The table below is copied by hand from the design's decision rows, so a config edit that drifts
from the pre-registration fails here instead of passing silently. The design file itself is
frozen by its SHA-256 (H8): it may not change once registered.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from fredpipe.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiments" / "dtw_v1_q2_indpro.yaml"
DESIGN = ROOT / "docs" / "experiments" / "dtw-v1.md"
DESIGN_SHA256 = "a470406cb1eb8ffdcc346bc07f86be3d1671f7b7e99727aa11720f44dff8ce6c"

# (design ID, attribute path on ExperimentConfig, value the design fixes)
DESIGN_TABLE = [
    ("B1", "data.vintage", "data/raw/fred-md-2026-11.csv"),
    ("A2", "data.targets", ["INDPRO"]),
    ("B7", "data.candidates.rule", "all"),
    ("B2", "data.start", pd.Period("1960-01", "M")),
    ("B3-B5", "data.train_end", pd.Period("1999-12", "M")),
    ("B3-B5", "data.val_end", pd.Period("2007-12", "M")),
    ("B3-B5", "data.end", pd.Period("2024-12", "M")),
    ("B6", "data.split_ratios", None),
    ("C1", "cleaning.outliers", "iqr10"),
    ("C2", "cleaning.missing", "ffill"),
    ("C3", "cleaning.max_missing_train", 0.10),
    ("C4", "cleaning.max_carry_months", 12),
    ("C5", "cleaning.drop_if_missing_after_train", False),
    (
        "F5",
        "selection.selector",
        ["dtw", "random_k", "correlation", "same_group", "target_only", "all"],
    ),
    ("D1", "dtw.view", "levels"),
    ("D2", "dtw.distance", "franses_wiemann"),
    ("D3", "dtw.fw_mode", "diff"),
    ("D4", "dtw.fw_weights", {"local": 1.0, "global": 1.0}),
    ("D5", "dtw.scaling", "znorm"),
    ("D7", "dtw.window", 12),
    ("D8", "dtw.normalize", "n_plus_m"),
    ("D9", "dtw.lookback_years", None),
    ("F6", "random_k.n_draws", 20),
    ("E5", "correlation.view", "transformed"),
    ("F1", "selection.cutoff.type", "top_k"),
    ("F2", "selection.cutoff.k", [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, "all"]),
    ("A3", "dataset.role", "pooled"),
    ("G3", "dataset.input_len", [12]),
    ("G4", "dataset.horizons", [1]),
    ("G1", "model.name", ["SmallMLP"]),
    ("G1", "model.params", {}),
    ("G5", "training.epochs", 300),
    ("G5", "training.patience", 30),
    ("G6", "training.batch_size", 64),
    ("G7", "training.lr", 1e-3),
    ("G8", "training.weight_decay", 5e-4),
    ("G9", "training.loss", "mse"),
    ("G10", "training.stop_metric", "mse"),
    ("H2-H3", "evaluation.benchmarks", ["random_walk", "mean", "ar"]),
    ("H2-H3", "evaluation.ar_order", "bic"),
    ("H4", "evaluation.subperiods", "nber"),
    ("G11", "seeds", list(range(10))),
]


def _get(cfg, path: str):
    head, *rest = path.split(".")
    if head in ("dtw", "random_k", "correlation"):
        obj = cfg.selection.params[head]
        for part in rest:
            obj = obj[part]
        return obj
    obj = getattr(cfg, head)
    for part in rest:
        obj = getattr(obj, part)
    return obj


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG)


@pytest.mark.parametrize(
    ("design_id", "path", "expected"), DESIGN_TABLE, ids=[f"{d}:{p}" for d, p, _ in DESIGN_TABLE]
)
def test_config_matches_design(cfg, design_id, path, expected):
    assert _get(cfg, path) == expected, f"{design_id}: {path}"


def test_smallmlp_defaults_are_the_design_model():
    """G1: 12 -> 32 ReLU -> 1, one hidden layer, weights shared across series."""
    from fredpipe.models import CHANNEL_INDEPENDENT, SmallMLPConfig

    d = SmallMLPConfig()
    assert (d.hidden_size, d.num_layers, d.activation, d.dropout) == (32, 1, "relu", 0.0)
    assert "SmallMLP" in CHANNEL_INDEPENDENT


def test_design_file_is_frozen():
    """H8: the pre-registration may not change; a new design is a new file (e.g. dtw-v2.md)."""
    assert hashlib.sha256(DESIGN.read_bytes()).hexdigest() == DESIGN_SHA256
