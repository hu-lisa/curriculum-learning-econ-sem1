"""Build the BasicTS 1.1.0 config for one run (F35–F39; SPEC.md §3.6).

Facts this module relies on were checked against the installed basicts 1.1.0 source and are
guarded by tests/test_basicts_contract.py:

- ``metrics`` accepts ``(name, callable)``; the runner passes the callable the keys of the
  forward dict that match its parameter names (``prediction``, ``targets``, ``targets_mask``),
  tensors shaped [batch, time, series]. Meters are named ``val/<name>``.
- ``target_metric`` (``MAE_target`` or ``MSE_target``, from ``training.stop_metric``) drives both
  the best checkpoint (``<Model>_best_val_<target_metric>.pt``) and ``EarlyStopping``, which reads
  ``val/{target_metric}``.
- Meters average per-batch metric values weighted by ``targets_mask.sum()`` (forecasting
  taskflow ``get_weight``). With the default ``null_val=NaN`` and no NaN in our datasets (the
  build rejects them) the mask is all ones, so the weight is batch x horizon x channels, i.e.
  proportional to the batch size, and ``val/MSE_target`` equals the MSE over every validation
  target value. A metric name is matched to a meter class by name (``METRIC_METER``): only
  ``RMSE`` gets the root-of-mean-square meter, so ``val/RMSE_target`` is the batch-weighted mean
  of per-batch RMSEs (logged for reference only, never used for stopping).
- With ``rescale=True`` predictions and targets are inverse-transformed before metrics and
  before ``test_results`` are saved (real units); the loss is computed on the normalised scale.
- The loss callable is rebuilt with ``types.FunctionType(fn.__code__, fn.__globals__)``: closures
  and default arguments are dropped. Loss and metric functions here are plain module-level
  functions with no defaults, and must keep a ``__name__`` (no ``functools.partial``).
- ``_save_results`` writes at offset ``batch_idx * current_batch_size``, so a smaller final batch
  lands in the wrong rows. The test set is therefore evaluated in ONE batch.
- ``test_interval`` defaults to 1 (test-set evaluation every epoch). It is set past the last
  epoch so the test set is only touched once, by the final evaluation of the best checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import torch
from basicts.configs import BasicTSForecastingConfig
from basicts.runners.callback import EarlyStopping

from fredpipe.config import ExperimentConfig, RunSpec, effective_model_params, model_classes

STOP_METRICS = {"mae": "MAE_target", "mse": "MSE_target"}  # training.stop_metric -> meter name
TARGET_METRIC = STOP_METRICS["mae"]  # the default


def target_metric_name(stop_metric: str) -> str:
    """BasicTS ``target_metric`` (meter and checkpoint name) for ``training.stop_metric``."""
    try:
        return STOP_METRICS[stop_metric]
    except KeyError:
        raise ValueError(f"stop_metric must be one of {sorted(STOP_METRICS)}") from None


def mae_target(
    prediction: torch.Tensor, targets: torch.Tensor, targets_mask: torch.Tensor
) -> torch.Tensor:
    """MAE on column 0 (the target) only."""
    m = targets_mask[..., 0:1].float()
    return (torch.abs(prediction[..., 0:1] - targets[..., 0:1]) * m).sum() / m.sum().clamp_min(1.0)


def mse_target(
    prediction: torch.Tensor, targets: torch.Tensor, targets_mask: torch.Tensor
) -> torch.Tensor:
    """MSE on column 0 (the target) only. The meter's batch-weighted mean is the true MSE."""
    m = targets_mask[..., 0:1].float()
    return (((prediction[..., 0:1] - targets[..., 0:1]) ** 2) * m).sum() / m.sum().clamp_min(1.0)


def rmse_target(
    prediction: torch.Tensor, targets: torch.Tensor, targets_mask: torch.Tensor
) -> torch.Tensor:
    """RMSE on column 0 (the target) only (per batch; the BasicTS meter averages batches)."""
    m = targets_mask[..., 0:1].float()
    mse = (((prediction[..., 0:1] - targets[..., 0:1]) ** 2) * m).sum() / m.sum().clamp_min(1.0)
    return torch.sqrt(mse)


def target_mae_loss(
    prediction: torch.Tensor, targets: torch.Tensor, targets_mask: torch.Tensor
) -> torch.Tensor:
    """Covariates role: L1 loss on the target column only."""
    m = targets_mask[..., 0:1].float()
    return (torch.abs(prediction[..., 0:1] - targets[..., 0:1]) * m).sum() / m.sum().clamp_min(1.0)


def target_mse_loss(
    prediction: torch.Tensor, targets: torch.Tensor, targets_mask: torch.Tensor
) -> torch.Tensor:
    """Covariates role: L2 loss on the target column only."""
    m = targets_mask[..., 0:1].float()
    return (((prediction[..., 0:1] - targets[..., 0:1]) ** 2) * m).sum() / m.sum().clamp_min(1.0)


def resolve_device(device: str) -> str | None:
    """Map ``auto | cpu | cuda:N`` to BasicTS's ``gpus`` string (None = CPU)."""
    if device == "cpu":
        return None
    if device == "auto":
        return "0" if torch.cuda.is_available() else None
    if device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"device {device} requested but CUDA is not available")
        return device.split(":", 1)[1]
    raise ValueError(f"unknown device {device!r}")


def loss_for(role: str, loss: str):
    """Pooled: all-channel BasicTS loss by name; covariates: target-column loss function."""
    if role == "pooled":
        return {"mae": "MAE", "mse": "MSE"}[loss]
    return {"mae": target_mae_loss, "mse": target_mse_loss}[loss]


def build_basicts_config(
    *,
    run: RunSpec,
    cfg: ExperimentConfig,
    dataset_dir: Path,
    ckpt_dir: Path,
    n_features: int,
    n_test_windows: int,
) -> BasicTSForecastingConfig:
    """BasicTSForecastingConfig for one run (target-only metrics, early stopping, rescale)."""
    output_len = max(cfg.dataset.horizons)
    model_cls, model_cfg_cls = model_classes(run.model)
    params = effective_model_params(run.model, cfg.model.params, run.input_len)
    model_config = model_cfg_cls(
        input_len=run.input_len, output_len=output_len, num_features=n_features, **params
    )
    if cfg.dataset.role == "pooled" and getattr(model_config, "individual", False):
        raise AssertionError(
            "role=pooled requires shared weights across channels (individual=False)"
        )
    t = cfg.training
    return BasicTSForecastingConfig(
        model=model_cls,
        model_config=model_config,
        dataset_name=run.run_id,
        dataset_params={
            "input_len": run.input_len,
            "output_len": output_len,
            "data_file_path": str(dataset_dir),
            "use_timestamps": True,
        },
        rescale=True,
        norm_each_channel=True,
        metrics=[
            ("MAE_target", mae_target),
            ("MSE_target", mse_target),
            ("RMSE_target", rmse_target),
            "MAE",
        ],
        target_metric=target_metric_name(t.stop_metric),
        best_metric="min",
        loss=loss_for(cfg.dataset.role, t.loss),
        optimizer_params={"lr": t.lr, "weight_decay": t.weight_decay},
        lr=t.lr,
        num_epochs=t.epochs,
        callbacks=[EarlyStopping(patience=t.patience)],
        ckpt_save_dir=str(ckpt_dir),
        seed=run.seed,
        gpus=resolve_device(t.device),
        save_results=True,
        train_batch_size=t.batch_size,
        val_batch_size=t.batch_size,
        test_batch_size=max(1, n_test_windows),  # one batch: avoids the _save_results offset bug
        test_interval=t.epochs + 1,  # never evaluate the test set during training
    )
