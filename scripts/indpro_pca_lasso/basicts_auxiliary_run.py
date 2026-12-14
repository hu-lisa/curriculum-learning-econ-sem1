"""Compare selected and random FRED-MD auxiliaries in BasicTS."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from basicts.configs import BasicTSForecastingConfig, BasicTSModelConfig
from basicts.data.base_dataset import BasicTSDataset
from basicts.models.NLinear import NLinear, NLinearConfig
from basicts.runners import BasicTSRunner
from basicts.runners.callback.callback import BasicTSCallback
from easytorch.device import get_device_type, set_device_type

from pca_decomposition import load_fredmd_vintage, select_auxiliary_series


class _VintageWindowDataset(BasicTSDataset):
    """Give BasicTS univariate windows from the requested series."""

    def __init__(
        self, dataset_name, mode, *, dataset_path, training_path, input_len, output_len
    ):
        super().__init__(dataset_name, mode)
        self.input_len, self.output_len = input_len, output_len
        with np.load(dataset_path, allow_pickle=False) as saved:
            self.values = saved["values"]
            if str(mode) != "train":
                starts = saved[str(mode)]
                self.samples = np.column_stack((np.zeros_like(starts), starts))
        if str(mode) == "train":
            self.samples = np.load(training_path, allow_pickle=False)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, item):
        series, start = self.samples[item]
        history = self.values[start - self.input_len:start, series, None]
        forecast = self.values[start:start + self.output_len, series, None]
        return {"inputs": torch.from_numpy(history), "targets": torch.from_numpy(forecast)}


class _BudgetCallback(BasicTSCallback):
    def __init__(self, budget: int):
        self.budget = budget
        self.updates = 0
        self.validation = {}
        self.test = {}

    def on_compute_loss(self, runner, *, forward_return, **kwargs):
        prediction = forward_return["prediction"]
        if prediction.shape != forward_return["targets"].shape:
            raise ValueError("The model must return a univariate forecast of the requested length.")
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("The forecasting model produced nonfinite predictions.")

    def on_optimizer_step(self, runner):
        self.updates += 1

    def on_step_end(self, runner, *, step):
        if self.updates >= self.budget:
            runner.should_training_stop = True

    def on_validate_end(self, runner, **kwargs):
        self.validation = _metrics(runner, "val")

    def on_test_start(self, runner):
        if self.updates != self.budget:
            raise RuntimeError("Test evaluation requires the final optimizer update.")

    def on_test_end(self, runner):
        self.test = _metrics(runner, "test")


def compare_auxiliary_selection(
    csv_path: str | Path,
    target: str,
    *,
    train_end: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    test_end: str | pd.Timestamp,
    lookback: int,
    horizon: int,
    target_updates: int,
    auxiliary_updates: int,
    output_dir: str | Path,
    train_start: str | pd.Timestamp | None = None,
    batch_size: int = 32,
    seed: int = 0,
    model: type[torch.nn.Module] = NLinear,
    model_config: BasicTSModelConfig | None = None,
    selection_options: dict | None = None,
    auxiliary_pools: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Train matched BasicTS runs and return target validation and test metrics.

    End months are inclusive. Each training example forecasts its own series.
    Validation and test use rolling histories and forecast only the target.
    The random pool is sampled without replacement from the candidates scored
    by the selector. Its size, sample dates, starting weights, and optimizer
    budget match the selected run. Pass a BasicTS model and config to change
    the default NLinear model. Pass top-K or scoring options in selection_options.
    Pass auxiliary_pools to train explicit, equally sized pools on the same batches.
    """
    dimensions = (lookback, horizon, target_updates, auxiliary_updates, batch_size)
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in dimensions):
        raise ValueError("Lookback, horizon, update counts, and batch size must be positive integers.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer between 0 and 2**32 - 1.")
    lookback, horizon, target_updates, auxiliary_updates, batch_size = map(int, dimensions)
    seed = int(seed)
    train, validation, test = [
        pd.Period(end, freq="M").start_time for end in (train_end, validation_end, test_end)
    ]
    if not train < validation < test:
        raise ValueError("Use increasing training, validation, and test end months.")
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new comparison output directory. This one exists: {output}")
    if model_config is None:
        if model is not NLinear:
            raise ValueError("Supply the BasicTS model_config when using a custom model.")
        model_config = NLinearConfig(input_len=lookback, output_len=horizon)

    pool_rng, batch_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence(seed).spawn(2)
    ]
    if auxiliary_pools is None:
        options = {"horizons": tuple(range(1, horizon + 1)), **(selection_options or {})}
        selected = select_auxiliary_series(
            csv_path, target, train_end=train, train_start=train_start, **options
        )
        if not selected.series:
            raise ValueError("Select at least one auxiliary series.")
        random_pool = pool_rng.choice(
            selected.candidate_series, size=len(selected.series), replace=False
        ).tolist()
        pools = {"selected": selected.series, "random": random_pool}
    else:
        pools = {condition: list(pool) for condition, pool in auxiliary_pools.items()}
    if not pools or len({len(pool) for pool in pools.values()}) != 1:
        raise ValueError("Provide at least one pool and give each pool the same number of series.")
    pool_size = len(next(iter(pools.values())))
    if not 0 < pool_size <= auxiliary_updates * batch_size:
        raise ValueError("Set a positive pool size and enough auxiliary examples to include each series.")
    for condition, pool in pools.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", condition):
            raise ValueError(f"Invalid condition name: {condition!r}.")
        if target in pool or len(set(pool)) != len(pool):
            raise ValueError(f"Condition {condition!r} must contain distinct auxiliary series.")

    panel = load_fredmd_vintage(csv_path, through=test)
    if train_start is not None:
        panel = panel.loc[pd.Period(train_start, freq="M").start_time:]
    columns = [target, *sorted({series for pool in pools.values() for series in pool})]
    panel = panel[columns]
    training = panel.loc[:train]
    if not np.isfinite(training[columns[1:]].to_numpy()).all():
        raise ValueError("Every auxiliary series needs a complete training history.")
    means = training.mean()
    scales = training.std(ddof=0)
    if (scales <= 0).any() or not np.isfinite(scales).all():
        raise ValueError("Each benchmark series needs a finite, nonzero training standard deviation.")

    values = ((panel - means) / scales).to_numpy(dtype=np.float32)
    train_target, train_auxiliary, val_origins, test_origins = _window_origins(
        values[:, 0], panel.index, train, validation, test, lookback, horizon
    )
    target_plan, auxiliary_plan = _sample_batches(
        train_target, train_auxiliary, pool_size, target_updates, auxiliary_updates, batch_size, batch_rng
    )

    output.mkdir(parents=True)
    dataset_path = output / "windows.npz"
    np.savez_compressed(
        dataset_path, values=values, val=val_origins, test=test_origins,
        dates=panel.index.to_numpy(dtype="datetime64[M]"), series=np.array(columns),
    )
    column_ids = {name: i for i, name in enumerate(columns)}
    initial_state = None
    rows = []
    previous_device = get_device_type()
    set_device_type("cpu")
    try:
        for condition, pool in pools.items():
            # Assign each pool the same dates and per-slot exposure. The target plan is identical.
            ids = np.array([column_ids[name] for name in sorted(pool)])
            samples = auxiliary_plan.copy()
            auxiliary_rows = samples[:, 0, 0] >= 0
            samples[auxiliary_rows, :, 0] = ids[samples[auxiliary_rows, :, 0]]
            samples[~auxiliary_rows] = target_plan
            path = output / f"{condition}_training.npy"
            np.save(path, samples.reshape(-1, 2), allow_pickle=False)
            metrics, initial_state = _run_basicts(
                dataset_path=dataset_path, training_path=path, checkpoint_dir=output / condition,
                model=model, model_config=deepcopy(model_config), initial_state=initial_state,
                lookback=lookback, horizon=horizon, updates=target_updates + auxiliary_updates,
                batch_size=batch_size, seed=seed, target_scale=float(scales[target]),
            )
            rows.append({
                "condition": condition, "auxiliary_series": pool,
                "target_updates": target_updates, "auxiliary_updates": auxiliary_updates,
                "validation_windows": len(val_origins), "test_windows": len(test_origins), **metrics,
            })
    finally:
        set_device_type(previous_device)

    summary = pd.DataFrame(rows).set_index("condition")
    record = {
        "csv_path": str(Path(csv_path).resolve()), "target": target,
        "train_start": str(training.index[0].date()), "train_end": str(train.date()),
        "validation_end": str(validation.date()), "test_end": str(test.date()),
        "lookback": lookback, "horizon": horizon, "batch_size": batch_size, "seed": seed,
        "model": model.__name__, "target_training_mean": float(means[target]),
        "target_training_scale": float(scales[target]),
        "results": summary.reset_index().to_dict(orient="records"),
    }
    (output / "comparison.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return summary


def _window_origins(values, months, train, validation, test, lookback, horizon):
    starts = np.arange(lookback, len(values) - horizon + 1)
    if not starts.size:
        raise ValueError("The vintage is too short for the requested lookback and horizon.")
    first, last = months[starts], months[starts + horizon - 1]
    complete = np.lib.stride_tricks.sliding_window_view(
        np.isfinite(values), lookback + horizon
    ).all(axis=1)
    train_auxiliary = starts[last <= train]
    train_target = starts[complete & (last <= train)]
    val_origins = starts[complete & (first > train) & (last <= validation)]
    test_origins = starts[complete & (first > validation) & (last <= test)]
    if not len(train_target) or not len(val_origins) or not len(test_origins):
        raise ValueError("Training, validation, and test each need a complete target window.")
    return train_target, train_auxiliary, val_origins, test_origins


def _sample_batches(train_target, train_auxiliary, pool_size, target_updates, aux_updates, batch_size, rng):
    """Sample shared target batches, auxiliary dates and slots, and batch order."""
    target_plan = np.zeros((target_updates, batch_size, 2), dtype=np.int64)
    target_plan[:, :, 1] = rng.choice(train_target, size=(target_updates, batch_size))

    n_auxiliary = aux_updates * batch_size
    slots = np.resize(rng.permutation(pool_size), n_auxiliary)
    rng.shuffle(slots)
    aux_samples = np.column_stack((slots, rng.choice(train_auxiliary, size=n_auxiliary)))
    aux_samples = aux_samples.reshape(aux_updates, batch_size, 2)

    auxiliary_plan = np.full((target_updates + aux_updates, batch_size, 2), -1, dtype=np.int64)
    positions = np.sort(rng.choice(len(auxiliary_plan), aux_updates, replace=False))
    auxiliary_plan[positions] = aux_samples
    return target_plan, auxiliary_plan


def _metrics(runner: BasicTSRunner, split: str) -> dict[str, float]:
    return {metric: float(runner.meter_pool.get_value(f"{split}/{metric}")) for metric in ("MSE", "MAE")}


def _run_basicts(
    *, dataset_path, training_path, checkpoint_dir, model, model_config, initial_state,
    lookback, horizon, updates, batch_size, seed, target_scale, after_fit=None,
):
    budget = _BudgetCallback(updates)
    config = BasicTSForecastingConfig(
        model=model, model_config=model_config, dataset_name="fredmd_vintage",
        dataset_type=_VintageWindowDataset,
        dataset_params={"dataset_path": str(dataset_path), "training_path": str(training_path)},
        input_len=lookback, output_len=horizon,
        num_epochs=None,
        # Leave one step of headroom for the runner's stop check. The callback enforces the budget.
        num_steps=updates + 1,
        val_interval=updates, test_interval=updates, eval_after_train=False,
        train_batch_size=batch_size, val_batch_size=batch_size, test_batch_size=batch_size,
        train_data_shuffle=False, val_data_shuffle=False, test_data_shuffle=False,
        scaler=None, null_val=np.nan, loss="MSE", metrics=["MSE", "MAE"], target_metric="MSE",
        callbacks=[budget], seed=seed, deterministic=True, gpus=None,
        ckpt_save_dir=str(checkpoint_dir), save_results=False,
    )
    config.save()
    runner = BasicTSRunner(config)
    if initial_state is None:
        initial_state = deepcopy(runner.model.state_dict())
    else:
        runner.model.load_state_dict(initial_state)
    runner.train()
    if budget.updates != updates or not budget.validation or not budget.test:
        raise RuntimeError(f"Expected both evaluations after {updates} optimizer updates, got {budget.updates}.")
    if after_fit is not None:
        after_fit(runner.model)
    scores = {}
    for label, metrics in (("validation", budget.validation), ("test", budget.test)):
        scores[f"{label}_mse"] = metrics["MSE"] * target_scale**2
        scores[f"{label}_mae"] = metrics["MAE"] * target_scale
    return {"optimizer_updates": budget.updates, **scores}, initial_state
