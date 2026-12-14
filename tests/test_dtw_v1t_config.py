"""DTW experiment v1t (docs/experiments/dtw-v1t.md): its config is v1's with exactly one change.

The parsed YAMLs (not the text, so comments do not matter) must be identical except for
``name`` and ``selection.params.dtw.view`` (design row D1: levels -> transformed).
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from fredpipe.config import load_config

EXP = Path(__file__).resolve().parents[1] / "configs" / "experiments"
V1 = EXP / "dtw_v1_q2_indpro.yaml"
V1T = EXP / "dtw_v1t_q2_indpro.yaml"


def test_v1t_differs_from_v1_only_in_name_and_dtw_view():
    v1 = yaml.safe_load(V1.read_text())
    v1t = yaml.safe_load(V1T.read_text())
    assert v1t["name"] == "dtw_v1t_q2_indpro"
    assert v1["selection"]["params"]["dtw"]["view"] == "levels"
    assert v1t["selection"]["params"]["dtw"]["view"] == "transformed"
    a, b = copy.deepcopy(v1), copy.deepcopy(v1t)
    for d in (a, b):
        del d["name"]
        del d["selection"]["params"]["dtw"]["view"]
    assert a == b


def test_v1t_loads_with_the_same_resolved_settings_as_v1():
    """After merging with the defaults the only differences are still name and dtw.view."""
    c1, ct = load_config(V1), load_config(V1T)
    p1, pt = c1.selection.params_for("dtw"), ct.selection.params_for("dtw")
    assert {k: v for k, v in p1.items() if k != "view"} == {
        k: v for k, v in pt.items() if k != "view"
    }
    for part in ("data", "cleaning", "dataset", "model", "training", "evaluation", "seeds"):
        assert getattr(c1, part) == getattr(ct, part), part
    assert c1.selection.selector == ct.selection.selector
    assert c1.selection.cutoff == ct.selection.cutoff
    for s in c1.selection.selector:
        if s != "dtw":
            assert c1.selection.params_for(s) == ct.selection.params_for(s), s
