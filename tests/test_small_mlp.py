"""SmallMLP (design G1): shapes, size, shared weights, lookup/role checks, and a pipeline run."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from fredpipe.config import ConfigError, check_model_role, model_classes
from fredpipe.evaluate.results_table import read_results
from fredpipe.models import SmallMLP, SmallMLPConfig
from fredpipe.pipeline import run_experiment

REPO = Path(__file__).resolve().parents[1]


def _model(num_features: int = 5, **kw) -> SmallMLP:
    torch.manual_seed(0)
    return SmallMLP(SmallMLPConfig(input_len=12, output_len=1, num_features=num_features, **kw))


def _n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("output_len", [1, 3])
def test_output_shape(output_len):
    m = SmallMLP(SmallMLPConfig(input_len=12, output_len=output_len, num_features=7))
    out = m(torch.randn(4, 12, 7))
    assert out.shape == (4, output_len, 7)


def test_default_size_is_12_32_relu_1_with_449_parameters():
    m = _model()
    assert _n_params(m) == 12 * 32 + 32 + 32 * 1 + 1 == 449
    assert [type(x).__name__ for x in m.mlp] == ["Linear", "ReLU", "Linear"]


def test_weights_are_shared_across_series():
    """Pooled role: one set of weights for every series. Permuting the series permutes the
    outputs the same way, and the parameter count does not depend on num_features."""
    m = _model(num_features=6).eval()
    x = torch.randn(8, 12, 6)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    torch.testing.assert_close(m(x[:, :, perm]), m(x)[:, :, perm])
    assert {_n_params(_model(num_features=n)) for n in (1, 6, 122)} == {449}


def test_more_layers_and_options():
    m = _model(num_layers=2, hidden_size=8, activation="tanh", dropout=0.1)
    assert _n_params(m) == (12 * 8 + 8) + (8 * 8 + 8) + (8 + 1)
    with pytest.raises(ValueError, match="activation"):
        _model(activation="swish")
    with pytest.raises(ValueError, match="num_layers"):
        _model(num_layers=0)


def test_lookup_checks_fredpipe_models_first_and_role_accepts_pooled():
    assert model_classes("SmallMLP") == (SmallMLP, SmallMLPConfig)
    assert model_classes("DLinear")[0].__name__ == "DLinear"  # basicts.models still works
    check_model_role("SmallMLP", {}, "pooled", 12)
    check_model_role("SmallMLP", {"hidden_size": 16, "num_layers": 2}, "pooled", 12)
    with pytest.raises(ConfigError, match="unknown config key"):
        check_model_role("SmallMLP", {"width": 3}, "pooled", 12)
    with pytest.raises(ConfigError, match="activation"):
        check_model_role("SmallMLP", {"activation": "swish"}, "pooled", 12)
    with pytest.raises(ConfigError, match="neither fredpipe.models nor basicts.models"):
        model_classes("NoSuchModel")


def test_three_epoch_training_run_through_the_pipeline(tmp_path, synth_vintage):
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / "smoke_test.yaml").read_text())
    cfg["name"] = "smallmlp_smoke"
    cfg["data"]["vintage"] = str(synth_vintage)
    cfg["selection"] = {"selector": ["correlation"], "cutoff": {"type": "top_k", "k": [0, 5]}}
    cfg["model"] = {"name": "SmallMLP"}
    cfg["training"] = {
        "epochs": 3,
        "patience": 2,
        "device": "cpu",
        "loss": "mse",
        "stop_metric": "mse",
    }
    yml = tmp_path / "smallmlp.yaml"
    yml.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "outputs"
    summary = run_experiment(yml, outputs_root=out)
    assert len(summary.completed) == 2  # shared k=0 (target_only) and correlation k=5
    res = read_results(out / "results" / "results.parquet", "smallmlp_smoke")
    assert set(res["model"]) == {"SmallMLP"} and res["rmse"].notna().all()
    assert res["best_epoch"].between(1, 3).all()  # found via the MSE_target checkpoint
    for run_id in res["run_id"]:
        ckpts = list((out / "runs" / "smallmlp_smoke" / run_id / "basicts").rglob("*.pt"))
        best = [c for c in ckpts if c.name == "SmallMLP_best_val_MSE_target.pt"]
        assert len(best) == 1
        state = torch.load(best[0], map_location="cpu", weights_only=False)["model_state_dict"]
        assert sum(v.numel() for v in state.values()) == 449  # same size at k=0 and k=5
