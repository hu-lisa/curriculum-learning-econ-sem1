"""Pin the BasicTS 1.1.0 behaviour fredpipe relies on (SPEC.md §3.6, docs/DECISIONS.md).

Each test fails if BasicTS changes the behaviour, so an upgrade cannot silently break scoring.
They run real (tiny) trainings on CPU, a few seconds in total.
"""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from basicts import BasicTSLauncher
from basicts.models.DLinear import DLinearConfig
from basicts.runners.basicts_runner import BasicTSRunner
from basicts.runners.callback import EarlyStopping
from basicts.runners.taskflow.forecasting_taskflow import BasicTSForecastingTaskFlow
from basicts.utils.constants import BasicTSMode

from fredpipe.build import basicts_config as bc
from fredpipe.build.basicts_dataset import read_test_results, write_dataset
from fredpipe.config import config_from_dict, expand_runs
from fredpipe.data.panel import Panel
from fredpipe.train.run_one import _reset_basicts_loggers

L = 12


def _panel(scale: float = 10.0, level: float = 100.0) -> Panel:
    """Three channels with very different scales; the target has mean ~100, sd ~10."""
    idx = pd.period_range("1990-01", "2009-12", freq="M")
    r = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "T": level + scale * r.normal(size=len(idx)),
            "A": 5 + r.normal(size=len(idx)),
            "B": 0.1 * r.normal(size=len(idx)),
        },
        index=idx,
    )
    P = lambda s: pd.Period(s, "M")  # noqa: E731
    meta = pd.DataFrame(
        {"group_id": [1, 1, 1], "group_name": "x", "tcode": 1}, index=["T", "A", "B"]
    )
    return Panel(
        target="T",
        levels=df,
        transformed=df,
        metadata=meta,
        train=(P("1990-01"), P("2002-12")),
        val=(P("2003-01"), P("2005-12")),
        test=(P("2006-01"), P("2009-12")),
        dropped=pd.DataFrame(columns=["mnemonic", "reason"]),
    )


def _train(
    tmp: Path,
    *,
    epochs=4,
    patience=10,
    lr=1e-3,
    test_bs: int | None = None,
    seed=0,
    stop_metric: str = "mae",
):
    panel = _panel()
    meta = write_dataset(
        panel.transformed,
        panel,
        input_len=L,
        horizons=[1],
        role="pooled",
        out_dir=tmp / "dataset",
        kind="subset",
    )
    cfg = config_from_dict(
        {
            "name": "t",
            "selection": {"selector": "all"},
            "training": {
                "epochs": epochs,
                "patience": patience,
                "lr": lr,
                "batch_size": 16,
                "device": "cpu",
                "stop_metric": stop_metric,
            },
            "seeds": [seed],
        }
    )
    run = expand_runs(cfg, "x" * 64, "y" * 64)[0]
    bcfg = bc.build_basicts_config(
        run=run,
        cfg=cfg,
        dataset_dir=tmp / "dataset",
        ckpt_dir=tmp / "basicts",
        n_features=3,
        n_test_windows=meta["n_windows"]["test"],
    )
    if test_bs is not None:
        bcfg.test_batch_size = test_bs
    _reset_basicts_loggers()
    BasicTSLauncher.launch_training(bcfg)
    _reset_basicts_loggers()
    return panel, meta, bcfg, tmp / "basicts" / bcfg.md5


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    return _train(tmp_path_factory.mktemp("bts"))


def test_ckpt_dir_is_ckpt_save_dir_slash_md5(trained):
    _, _, bcfg, root = trained
    assert root.is_dir() and root.name == bcfg.md5
    assert (root / "test_results").is_dir()


def test_metric_names_in_meter_and_best_checkpoint(trained):
    *_, root = trained
    logs = list(root.glob("training_log_*.log"))
    assert len(logs) == 1
    text = logs[0].read_text()
    assert "val/MAE_target:" in text and "val/MSE_target:" in text and "val/RMSE_target:" in text
    assert (root / f"DLinear_best_val_{bc.TARGET_METRIC}.pt").exists()


def test_rescale_gives_real_units(trained):
    """With rescale=True the saved targets equal the raw data and predictions are on its scale."""
    panel, meta, _, root = trained
    res = read_test_results(root / "test_results", meta)
    truth = panel.transformed.loc[panel.test[0] : panel.test[1]].to_numpy(np.float32)
    np.testing.assert_allclose(res["targets"][:, 0, :], truth, rtol=1e-4, atol=1e-4)
    assert 50 < res["prediction"][:, 0, 0].mean() < 150  # target mean ~100, not ~0


def test_test_results_are_headerless_memmaps(trained):
    """BasicTS writes raw np.memmap files named .npy; np.load cannot read them."""
    *_, root = trained
    with open(root / "test_results" / "prediction.npy", "rb") as f:
        assert f.read(6) != b"\x93NUMPY"
    with pytest.raises(ValueError):
        np.load(root / "test_results" / "prediction.npy")


def test_save_results_offset_bug_needs_single_test_batch(tmp_path):
    """With a test batch size that does not divide the test windows, BasicTS 1.1.0 writes the
    last partial batch at the wrong offset (rows end up zero). fredpipe evaluates the test set in
    one batch. If this test fails, BasicTS fixed the bug and the workaround can go."""
    panel, meta, _, root = _train(tmp_path, epochs=1, test_bs=10)
    n = meta["n_windows"]["test"]
    assert n % 10 != 0
    res = read_test_results(root / "test_results", meta)
    truth = panel.transformed.loc[panel.test[0] : panel.test[1]].to_numpy(np.float32)[:, 0]
    assert not np.allclose(res["targets"][:, 0, 0], truth, atol=1e-3)
    assert np.all(res["targets"][-(n % 10) :, 0, 0] == 0)


def test_early_stopping_watches_val_target_metric(tmp_path):
    src = inspect.getsource(EarlyStopping.on_validate_end)
    assert "val/{runner.target_metric}" in src
    # lr=0: the validation metric never improves after epoch 1 → stop at epoch 1 + patience
    *_, root = _train(tmp_path, epochs=50, patience=2, lr=0.0)
    log = next(root.glob("training_log_*.log")).read_text()
    assert "Early stopping at epoch 3" in log


def test_dlinear_individual_defaults_false():
    f = {x.name: x for x in dataclasses.fields(DLinearConfig)}
    assert f["individual"].default is False


def test_loss_is_rebuilt_without_closures_or_defaults():
    """BasicTS rebuilds the loss with types.FunctionType(code, globals): closures and defaults
    are dropped, so fredpipe's loss/metric functions must not rely on either."""
    assert "types.FunctionType(" in inspect.getsource(BasicTSRunner.__init__)
    for fn in (bc.mae_target, bc.rmse_target, bc.target_mae_loss, bc.target_mse_loss):
        assert fn.__closure__ is None and fn.__defaults__ is None
        assert list(inspect.signature(fn).parameters) == ["prediction", "targets", "targets_mask"]


def test_each_run_gets_its_own_training_log(tmp_path):
    *_, root1 = _train(tmp_path / "a", epochs=1, seed=1)
    *_, root2 = _train(tmp_path / "b", epochs=1, seed=2)
    for r in (root1, root2):
        logs = list(r.glob("training_log_*.log"))
        assert len(logs) == 1 and "Epoch 1" in logs[0].read_text()


# ---------------------------------------------------------------------------- stop metric


def _rerun_validation(bcfg, ckpt: Path, batch_size: int) -> tuple[dict, int]:
    """BasicTS's own validation loop on ``ckpt`` at ``val_batch_size=batch_size``.

    Returns the target meters and the number of batches.
    """
    import basicts.runners.basicts_runner as br
    import torch

    c = dataclasses.replace(bcfg) if dataclasses.is_dataclass(bcfg) else bcfg
    c.val_batch_size = batch_size
    _reset_basicts_loggers()
    r = BasicTSRunner(c)
    r.init_logger(logger_name="BasicTS-rerun", log_file_name="rerun_log")
    r.scaler.fit(br.Builder._build_dataset(r.cfg, BasicTSMode.TRAIN).data)  # as on_eval_start
    r._load_model(str(ckpt))
    r._init_validation()
    r.model.eval()
    with torch.no_grad():
        r._eval_loop(BasicTSMode.VAL)
    _reset_basicts_loggers()
    names = ("MSE_target", "MAE_target", "RMSE_target")
    return {k: r.meter_pool.get_value(f"val/{k}") for k in names}, len(r.val_data_loader)


def test_val_mse_meter_is_the_true_validation_mse(trained):
    """The validation meter must give the MSE over ALL validation target values, whatever the
    batching. With one batch holding the whole set the meter value is that MSE by definition;
    uneven batches (36 windows in batches of 5 or 16) must reproduce it."""
    _, meta, bcfg, root = trained
    n_val = meta["n_windows"]["val"]
    ckpt = root / f"DLinear_best_val_{bcfg.target_metric}.pt"
    whole, n_batches = _rerun_validation(bcfg, ckpt, n_val)
    assert n_batches == 1
    for bs in (5, 16):
        assert n_val % bs != 0  # the last batch is smaller
        got, nb = _rerun_validation(bcfg, ckpt, bs)
        assert nb > 1
        assert got["MSE_target"] == pytest.approx(whole["MSE_target"], rel=1e-6)
        assert got["MAE_target"] == pytest.approx(whole["MAE_target"], rel=1e-6)
    # documented caveat (DECISIONS.md): RMSE_target is a mean of per-batch RMSEs, not the RMSE
    got5, _ = _rerun_validation(bcfg, ckpt, 5)
    assert abs(got5["RMSE_target"] - whole["RMSE_target"]) > 1e-3 * whole["RMSE_target"]


def test_meter_weights_are_batch_size_weights():
    """Installed classes: AvgMeter for our metric names, weight = targets_mask.sum(); with no
    NaN the weighted mean of per-batch target MSEs is the pooled MSE."""
    from basicts.metrics import METRIC_METER
    from basicts.utils.mask import null_val_mask
    from basicts.utils.meter_pool import MeterPool

    assert not {"MAE_target", "MSE_target"} & set(METRIC_METER)  # default AvgMeter
    src = inspect.getsource(BasicTSRunner._eval_loop)
    assert "self.taskflow.get_weight(forward_return)" in src
    flow = BasicTSForecastingTaskFlow()
    pool = MeterPool()
    pool.register("val/MSE_target", "val")
    rng = np.random.default_rng(0)
    import torch

    preds, trues = [], []
    for b in (64, 64, 17):
        y = torch.tensor(rng.normal(size=(b, 1, 6)))
        f = y + torch.tensor(rng.normal(0, 2, size=(b, 1, 6)))
        mask = null_val_mask(y, float("nan"))
        value = bc.mse_target(f, y, mask).item()
        pool.update("val/MSE_target", value, flow.get_weight({"targets_mask": mask}))
        preds.append(f[..., 0].numpy())
        trues.append(y[..., 0].numpy())
    pooled = float(np.mean((np.concatenate(preds) - np.concatenate(trues)) ** 2))
    assert pool.get_value("val/MSE_target") == pytest.approx(pooled, rel=1e-12)


def test_stop_metric_mse_picks_the_epoch_with_the_lowest_val_mse(tmp_path):
    """training.stop_metric: mse -> target_metric MSE_target -> the best checkpoint is the
    epoch with the lowest logged val/MSE_target."""
    import re

    import torch

    _, _, bcfg, root = _train(tmp_path, epochs=8, lr=3e-2, stop_metric="mse")
    assert bcfg.target_metric == "MSE_target"
    ckpt = root / "DLinear_best_val_MSE_target.pt"
    assert ckpt.exists() and not (root / "DLinear_best_val_MAE_target.pt").exists()
    (log,) = root.glob("training_log_*.log")
    vals = [float(v) for v in re.findall(r"val/MSE_target: ([0-9.]+)", log.read_text())]
    assert len(vals) == 8
    best_epoch = int(torch.load(ckpt, map_location="cpu", weights_only=False)["epoch"])
    assert vals[best_epoch - 1] == min(vals)
