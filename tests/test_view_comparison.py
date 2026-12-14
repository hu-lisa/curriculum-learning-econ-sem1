"""DTW experiment v1 vs v1t comparison (fredpipe.analysis.view_comparison): overlap, Jaccard,
Spearman on toy selection files, and an end-to-end run on fabricated outputs."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from fredpipe.analysis import cutoff as co
from fredpipe.analysis import view_comparison as vc

sys.path.insert(0, str(Path(__file__).parent))
from test_q2_cutoff import build_experiment  # noqa: E402

NAMES = [f"S{i}" for i in range(10)]
LEVELS = NAMES  # S0, S1, ..., S9
TRANSFORMED = ["S0", "S2", "S1", "S9", "S8", "S3", "S4", "S5", "S6", "S7"]
CORRELATION = ["S2", "S0", "S9", "S1", "S7", "S8", "S3", "S4", "S6", "S5"]


def _write_selection(path: Path, order: list[str]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "kind": "ranking",
            "order": range(1, len(order) + 1),
            "mnemonic": order,
            "score": range(len(order)),
            "group_id": 1,
            "group_name": "Output and income",
        }
    ).to_csv(path / "selection.csv", index=False)


def test_overlap_and_jaccard_on_toy_selection_files(tmp_path):
    for name, order in (("lv", LEVELS), ("tr", TRANSFORMED), ("co", CORRELATION)):
        _write_selection(tmp_path / name, order)
    r = {
        "dtw_levels": list(vc.read_ranking(tmp_path / "lv" / "selection.csv")["mnemonic"]),
        "dtw_transformed": list(vc.read_ranking(tmp_path / "tr" / "selection.csv")["mnemonic"]),
        "correlation": list(vc.read_ranking(tmp_path / "co" / "selection.csv")["mnemonic"]),
    }
    t = vc.ranking_overlap(r, [1, 2, 3, 5]).set_index(["pair", "k"])
    # levels {S0..S4} vs transformed {S0,S2,S1,S9,S8}: common S0,S1,S2 -> 3, union 7
    assert t.loc[("dtw_levels vs dtw_transformed", 5), "overlap"] == 3
    assert t.loc[("dtw_levels vs dtw_transformed", 5), "jaccard"] == pytest.approx(3 / 7)
    # top-3: levels {S0,S1,S2} vs correlation {S2,S0,S9}: 2 common, union 4
    assert t.loc[("dtw_levels vs correlation", 3), "overlap"] == 2
    assert t.loc[("dtw_levels vs correlation", 3), "jaccard"] == pytest.approx(0.5)
    # top-1: transformed S0 vs correlation S2: none
    assert t.loc[("dtw_transformed vs correlation", 1), "overlap"] == 0
    assert t.loc[("dtw_transformed vs correlation", 1), "jaccard"] == 0
    # top-5: transformed {S0,S2,S1,S9,S8} vs correlation {S2,S0,S9,S1,S7}: 4 common, union 6
    assert t.loc[("dtw_transformed vs correlation", 5), "overlap"] == 4
    assert t.loc[("dtw_transformed vs correlation", 5), "jaccard"] == pytest.approx(4 / 6)
    assert vc.spearman(LEVELS, LEVELS) == pytest.approx(1.0)
    assert vc.spearman(LEVELS, LEVELS[::-1]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        vc.spearman(LEVELS, [*LEVELS[:-1], "X"])


def test_end_to_end_on_fabricated_outputs(tmp_path):
    build_experiment(tmp_path / "src")
    for exp, order in (("v1", LEVELS), ("v1t", TRANSFORMED)):
        shutil.copytree(tmp_path / "src" / "runs" / "fake", tmp_path / "runs" / exp)
        _write_selection(tmp_path / "runs" / exp / "selection" / "INDPRO" / "dtw", order)
        _write_selection(
            tmp_path / "runs" / exp / "selection" / "INDPRO" / "correlation", CORRELATION
        )
        co.run_q2(exp, tmp_path, tmp_path / "analysis" / "q2" / exp)
    out = tmp_path / "cmp"
    info = vc.run_view_comparison("v1", "v1t", tmp_path, out)
    assert info["correlation_ranking_identical_in_v1_and_v1t"]
    for f in ("ranking_overlap.csv", "neighbours_side_by_side.csv", "cutoff_comparison.csv",
              vc.PLOT_NAME, vc.SUMMARY_NAME):  # fmt: skip
        assert (out / f).exists(), f
    ov = pd.read_csv(out / "ranking_overlap.csv")
    assert sorted(ov["k"].unique()) == [1, 2, 5, 10]  # the run list's dtw grid without 0 and all
    cc = pd.read_csv(out / "cutoff_comparison.csv")
    assert len(cc) == 4 and set(cc["period"]) == {"overall", "covid_excluded"}
    text = (out / vc.SUMMARY_NAME).read_text()
    assert "exploratory" in text.lower()
    # a Q2 folder with another name is passed explicitly
    shutil.move(tmp_path / "analysis" / "q2" / "v1", tmp_path / "analysis" / "q2" / "old_name")
    with pytest.raises(FileNotFoundError, match="--v1-q2"):
        vc.run_view_comparison("v1", "v1t", tmp_path, out)
    vc.run_view_comparison("v1", "v1t", tmp_path, out, v1_q2=tmp_path / "analysis/q2/old_name")


def test_cutoff_comparison_writes_none_for_an_empty_f4_value():
    row = {"period": "overall", "best_k": "1", "cutoff_1se": "3", "detrimental_from": None,
           "dtw_stops_beating_random": "5"}  # fmt: skip
    cc = vc.cutoff_comparison(
        {"x": {"primary": row, "secondary": {**row, "period": "covid_excluded"}}}
    )
    assert list(cc["detrimental_from"]) == ["none", "none"]
    assert list(cc["best_k"]) == ["1", "1"]
