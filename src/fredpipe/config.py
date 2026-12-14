"""Experiment configuration (F33, F34; SPEC.md §2.3 and §4).

- Load an experiment YAML and merge it over ``configs/defaults.yaml``; unknown keys are an error.
- Typed dataclasses for every section, with validation.
- Expand sweepable lists into a run list and give each run a stable ``run_id``.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from fredpipe.utils.hashing import sha256_json

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULTS_PATH = REPO_ROOT / "configs" / "defaults.yaml"

# Paths of sweepable keys. A scalar given for one of these is treated as a one-element list.
SWEEPABLE: tuple[tuple[str, ...], ...] = (
    ("data", "targets"),
    ("selection", "selector"),
    ("selection", "cutoff", "k"),
    ("dataset", "input_len"),
    ("model", "name"),
    ("seeds",),
)
# Maps whose keys are free-form (validated elsewhere): selector params and model params.
_FREE_FORM: tuple[tuple[str, ...], ...] = (("selection", "params"), ("model", "params"))

ROLE_DEFAULT_MODEL = {"pooled": "DLinear", "covariates": "TimeXer"}
CANDIDATE_RULES = ("all", "exclude_target_group", "only_groups", "list")
CUTOFF_TYPES = ("top_k", "score_threshold", "module_default")
BENCHMARKS = ("random_walk", "mean", "ar")
_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


class ConfigError(ValueError):
    """Raised for any invalid configuration."""


# --------------------------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidatesConfig:
    """Candidate pool rule (F4)."""

    rule: str = "all"
    groups: list[int] | None = None
    series: list[str] | None = None


@dataclass(frozen=True)
class DataConfig:
    """Data section: vintage, targets, candidate pool, dates and splits (F1–F6)."""

    vintage: str
    metadata: str
    recessions: str
    targets: list[str]
    candidates: CandidatesConfig
    start: pd.Period
    end: pd.Period
    train_end: pd.Period
    val_end: pd.Period
    split_ratios: list[float] | None = None

    def resolve(self, path: str) -> Path:
        """Resolve a (possibly relative) data path against the repository root."""
        p = Path(path)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def vintage_path(self) -> Path:
        return self.resolve(self.vintage)

    @property
    def metadata_path(self) -> Path:
        return self.resolve(self.metadata)

    @property
    def recessions_path(self) -> Path:
        return self.resolve(self.recessions)


@dataclass(frozen=True)
class CleaningConfig:
    """Cleaning section (F8–F11)."""

    outliers: str = "iqr10"
    missing: str = "ffill"
    max_missing_train: float = 0.10
    max_carry_months: int = 12
    drop_if_missing_after_train: bool = False


@dataclass(frozen=True)
class CutoffConfig:
    """Cutoff for ranking selectors (F14)."""

    type: str = "top_k"
    k: list[int | str] = field(default_factory=lambda: [0])
    value: float | None = None


@dataclass(frozen=True)
class SelectionConfig:
    """Selection section: selectors to sweep, their params, and the cutoff."""

    selector: list[str]
    params: dict[str, dict[str, Any]]
    cutoff: CutoffConfig

    def params_for(self, name: str) -> dict[str, Any]:
        """Fully resolved params for selector ``name`` (class defaults overlaid by YAML)."""
        from fredpipe.selection.registry import get_selector

        cls = get_selector(name)
        return {**copy.deepcopy(cls.default_params), **copy.deepcopy(self.params.get(name, {}))}


@dataclass(frozen=True)
class DatasetConfig:
    """BasicTS dataset section (F30–F32)."""

    role: str = "pooled"
    input_len: list[int] = field(default_factory=lambda: [12])
    horizons: list[int] = field(default_factory=lambda: [1])


@dataclass(frozen=True)
class ModelConfig:
    """Model section (F35)."""

    name: list[str] = field(default_factory=lambda: ["auto"])
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingConfig:
    """Training section (F36–F39)."""

    epochs: int = 300
    patience: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 5e-4
    loss: str = "mae"
    device: str = "auto"
    stop_metric: str = "mae"  # early stopping / best checkpoint: val MAE or MSE on the target


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation section (F41–F45)."""

    benchmarks: list[str] = field(default_factory=lambda: list(BENCHMARKS))
    ar_order: str | int = "bic"
    subperiods: str = "nber"


@dataclass(frozen=True)
class ExperimentConfig:
    """A fully merged and validated experiment configuration."""

    name: str
    data: DataConfig
    cleaning: CleaningConfig
    selection: SelectionConfig
    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    seeds: list[int]
    raw: dict[str, Any] = field(repr=False, default_factory=dict)  # merged dict, as given


@dataclass(frozen=True)
class RunSpec:
    """One run: (target, selector, draw, k, model, input_len, seed) plus the shared settings."""

    experiment: str
    run_id: str
    target: str
    selector: str
    selector_params: dict[str, Any]
    kind: str
    draw: int | None
    selection_seed: int
    k: int | str | None  # int or "all" for top_k rankings; None otherwise
    model: str
    input_len: int
    seed: int
    note: str
    resolved: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def selection_label(self) -> str:
        """``<selector>`` or ``<selector>-d<draw>`` (folder name under selection/<target>/)."""
        return self.selector if self.draw is None else f"{self.selector}-d{self.draw}"


# --------------------------------------------------------------------------------------------
# Loading and merging
# --------------------------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def _check_unknown(given: dict, ref: dict, path: tuple[str, ...] = ()) -> None:
    for k, v in given.items():
        here = (*path, str(k))
        if k not in ref:
            where = ".".join(here)
            allowed = ", ".join(sorted(map(str, ref)))
            raise ConfigError(f"unknown config key '{where}' (allowed here: {allowed})")
        if here in _FREE_FORM:
            if v is not None and not isinstance(v, dict):
                raise ConfigError(f"'{'.'.join(here)}' must be a mapping")
            continue
        if isinstance(ref[k], dict) and isinstance(v, dict):
            _check_unknown(v, ref[k], here)


def deep_merge(base: dict, override: dict, path: tuple[str, ...] = ()) -> dict:
    """Merge ``override`` over ``base``. Dicts merge recursively; lists and scalars replace.

    Inside ``selection.params`` each selector's dict is merged key by key.
    """
    out = copy.deepcopy(base)
    for k, v in override.items():
        here = (*path, str(k))
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v, here)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, defaults_path: str | Path | None = None) -> ExperimentConfig:
    """Load an experiment YAML, merge it over the defaults and validate it."""
    defaults = _read_yaml(Path(defaults_path) if defaults_path else DEFAULTS_PATH)
    exp = _read_yaml(Path(path))
    return config_from_dict(exp, defaults)


RENAMED_KEYS = {
    ("cleaning", "require_full_test"): (
        "cleaning.require_full_test was removed: it used val/test months to choose the pool. "
        "The opt-in replacement is cleaning.drop_if_missing_after_train (default false), which "
        "uses post-training information; by default the pool is decided from training months only"
    ),
}


def _check_renamed(exp: dict[str, Any]) -> None:
    for (section, key), msg in RENAMED_KEYS.items():
        if isinstance(exp.get(section), dict) and key in exp[section]:
            raise ConfigError(msg)


def config_from_dict(
    exp: dict[str, Any], defaults: dict[str, Any] | None = None
) -> ExperimentConfig:
    """Merge an experiment dict over ``defaults`` (default: configs/defaults.yaml) and validate."""
    if defaults is None:
        defaults = _read_yaml(DEFAULTS_PATH)
    _check_renamed(exp)
    _check_unknown(exp, defaults)
    merged = deep_merge(defaults, exp)
    return _build(merged)


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------


def _as_list(v: Any) -> list:
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _period(v: Any, key: str) -> pd.Period:
    try:
        return pd.Period(str(v), freq="M")
    except (ValueError, TypeError) as e:
        raise ConfigError(f"{key}: cannot parse {v!r} as a month (use YYYY-MM)") from e


def _unique(xs: list, key: str) -> None:
    if len(set(map(str, xs))) != len(xs):
        raise ConfigError(f"{key}: duplicate values in {xs}")


def ratios_to_dates(
    start: pd.Period, end: pd.Period, ratios: list[float]
) -> tuple[pd.Period, pd.Period]:
    """Convert [train, val, test] shares of the months in [start, end] into (train_end, val_end)."""
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-6:
        raise ConfigError(f"data.split_ratios must be 3 positive shares summing to 1, got {ratios}")
    n = (end - start).n + 1
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    if n_train < 1 or n_val < 1 or n_train + n_val >= n:
        raise ConfigError(f"data.split_ratios {ratios} leave an empty split for {n} months")
    return start + (n_train - 1), start + (n_train + n_val - 1)


def _build(m: dict[str, Any]) -> ExperimentConfig:
    name = m.get("name")
    if not name or not _NAME_RE.match(str(name)):
        raise ConfigError("'name' is required and may only contain letters, digits, '_' and '-'")

    # ---- data
    d = m["data"]
    start, end = _period(d["start"], "data.start"), _period(d["end"], "data.end")
    ratios = d.get("split_ratios")
    if ratios is not None:
        train_end, val_end = ratios_to_dates(start, end, [float(r) for r in ratios])
    else:
        train_end = _period(d["train_end"], "data.train_end")
        val_end = _period(d["val_end"], "data.val_end")
    if not (start < train_end < val_end < end):
        raise ConfigError(
            f"dates must satisfy start < train_end < val_end < end; got {start}, {train_end}, "
            f"{val_end}, {end}"
        )
    targets = [str(t) for t in _as_list(d["targets"])]
    if not targets:
        raise ConfigError("data.targets must name at least one series")
    _unique(targets, "data.targets")
    c = d.get("candidates") or {}
    cand = CandidatesConfig(
        rule=c.get("rule", "all"), groups=c.get("groups"), series=c.get("series")
    )
    if cand.rule not in CANDIDATE_RULES:
        raise ConfigError(
            f"data.candidates.rule must be one of {CANDIDATE_RULES}, got {cand.rule!r}"
        )
    if cand.rule == "only_groups":
        if not cand.groups or not all(isinstance(g, int) and 1 <= g <= 8 for g in cand.groups):
            raise ConfigError(
                "data.candidates.groups must list FRED-MD group ids 1-8 for rule=only_groups"
            )
    if cand.rule == "list" and not cand.series:
        raise ConfigError("data.candidates.series must list mnemonics for rule=list")
    data = DataConfig(
        vintage=str(d["vintage"]),
        metadata=str(d["metadata"]),
        recessions=str(d["recessions"]),
        targets=targets,
        candidates=cand,
        start=start,
        end=end,
        train_end=train_end,
        val_end=val_end,
        split_ratios=None if ratios is None else [float(r) for r in ratios],
    )

    # ---- cleaning
    cl = m["cleaning"]
    cleaning = CleaningConfig(
        outliers=cl["outliers"],
        missing=cl["missing"],
        max_missing_train=float(cl["max_missing_train"]),
        max_carry_months=int(cl["max_carry_months"]),
        drop_if_missing_after_train=bool(cl["drop_if_missing_after_train"]),
    )
    if cleaning.outliers not in ("iqr10", "none"):
        raise ConfigError("cleaning.outliers must be iqr10 or none")
    if cleaning.missing not in ("ffill", "drop_rows"):
        raise ConfigError("cleaning.missing must be ffill or drop_rows")
    if not 0 <= cleaning.max_missing_train < 1:
        raise ConfigError("cleaning.max_missing_train must be in [0, 1)")
    if cleaning.max_carry_months < 0:
        raise ConfigError("cleaning.max_carry_months must be >= 0")

    # ---- selection
    s = m["selection"]
    selectors = [str(x) for x in _as_list(s["selector"])]
    if not selectors:
        raise ConfigError("selection.selector must name at least one selector")
    _unique(selectors, "selection.selector")
    params = {str(k): dict(v or {}) for k, v in (s.get("params") or {}).items()}
    _validate_selector_params(selectors, params)
    co = s["cutoff"]
    cutoff = CutoffConfig(type=co["type"], k=_as_list(co.get("k", [0])), value=co.get("value"))
    if cutoff.type not in CUTOFF_TYPES:
        raise ConfigError(f"selection.cutoff.type must be one of {CUTOFF_TYPES}")
    if cutoff.type == "top_k":
        for k in cutoff.k:
            if not (k == "all" or (isinstance(k, int) and not isinstance(k, bool) and k >= 0)):
                raise ConfigError(
                    f"selection.cutoff.k values must be integers >= 0 or 'all', got {k!r}"
                )
        _unique(cutoff.k, "selection.cutoff.k")
    if cutoff.type == "score_threshold" and not isinstance(cutoff.value, (int, float)):
        raise ConfigError("selection.cutoff.value must be a number for type=score_threshold")
    selection = SelectionConfig(selector=selectors, params=params, cutoff=cutoff)

    # ---- dataset
    ds = m["dataset"]
    dataset = DatasetConfig(
        role=ds["role"],
        input_len=[int(x) for x in _as_list(ds["input_len"])],
        horizons=[int(h) for h in _as_list(ds["horizons"])],
    )
    if dataset.role not in ROLE_DEFAULT_MODEL:
        raise ConfigError("dataset.role must be pooled or covariates")
    if any(x < 1 for x in dataset.input_len):
        raise ConfigError("dataset.input_len must be >= 1")
    _unique(dataset.input_len, "dataset.input_len")
    if dataset.horizons != [1]:
        raise ConfigError("dataset.horizons: only [1] is supported for now (F49 is Later)")

    # ---- model
    mo = m["model"]
    model = ModelConfig(
        name=[str(x) for x in _as_list(mo["name"])], params=dict(mo.get("params") or {})
    )
    _unique(model.name, "model.name")
    for mname in model.name:
        resolved = resolve_model_name(mname, dataset.role)
        for L in dataset.input_len:
            check_model_role(resolved, model.params, dataset.role, L)

    # ---- training
    t = m["training"]
    training = TrainingConfig(
        epochs=int(t["epochs"]),
        patience=int(t["patience"]),
        batch_size=int(t["batch_size"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        loss=str(t["loss"]),
        device=str(t["device"]),
        stop_metric=str(t["stop_metric"]),
    )
    if training.epochs < 1 or training.patience < 1 or training.batch_size < 1:
        raise ConfigError("training.epochs, patience and batch_size must be >= 1")
    if training.loss not in ("mae", "mse"):
        raise ConfigError("training.loss must be mae or mse")
    if training.stop_metric not in ("mae", "mse"):
        raise ConfigError("training.stop_metric must be mae or mse")
    if not (training.device in ("auto", "cpu") or re.match(r"^cuda:\d+$", training.device)):
        raise ConfigError("training.device must be auto, cpu or cuda:<n>")

    # ---- evaluation
    e = m["evaluation"]
    evaluation = EvaluationConfig(
        benchmarks=[str(b) for b in _as_list(e["benchmarks"])],
        ar_order=e["ar_order"],
        subperiods=str(e["subperiods"]),
    )
    bad = set(evaluation.benchmarks) - set(BENCHMARKS)
    if bad:
        raise ConfigError(f"evaluation.benchmarks: unknown {sorted(bad)}; allowed {BENCHMARKS}")
    if not (
        evaluation.ar_order == "bic"
        or (isinstance(evaluation.ar_order, int) and evaluation.ar_order >= 1)
    ):
        raise ConfigError("evaluation.ar_order must be 'bic' or an integer >= 1")
    if evaluation.subperiods not in ("nber", "none"):
        raise ConfigError("evaluation.subperiods must be nber or none")

    seeds = [int(x) for x in _as_list(m["seeds"])]
    if not seeds:
        raise ConfigError("seeds must list at least one seed")
    _unique(seeds, "seeds")

    return ExperimentConfig(
        name=str(name),
        data=data,
        cleaning=cleaning,
        selection=selection,
        dataset=dataset,
        model=model,
        training=training,
        evaluation=evaluation,
        seeds=seeds,
        raw=m,
    )


def _validate_selector_params(selectors: list[str], params: dict[str, dict]) -> None:
    from fredpipe.selection.registry import get_selector, list_selectors

    registered = set(list_selectors())
    for name in selectors:
        if name not in registered:
            raise ConfigError(
                f"selection.selector: unknown selector {name!r}; registered: {sorted(registered)}"
            )
    for name, p in params.items():
        if name not in registered:
            raise ConfigError(f"selection.params.{name}: no selector registered under that name")
        cls = get_selector(name)
        unknown = sorted(set(p) - set(cls.default_params))
        if unknown:
            raise ConfigError(
                f"unknown config key(s) selection.params.{name}.{unknown[0]} "
                f"(allowed: {sorted(cls.default_params)})"
            )
        n_draws = p.get("n_draws", cls.default_params.get("n_draws"))
        if n_draws is not None and (not isinstance(n_draws, int) or n_draws < 1):
            raise ConfigError(f"selection.params.{name}.n_draws must be an integer >= 1")


def resolve_model_name(name: str, role: str) -> str:
    """``auto`` → the role's default model (DLinear for pooled, TimeXer for covariates)."""
    return ROLE_DEFAULT_MODEL[role] if name == "auto" else name


def model_classes(name: str) -> tuple[type, type]:
    """``(ModelClass, ModelConfigClass)`` for ``model.name``: fredpipe's own models
    (:mod:`fredpipe.models`, e.g. ``SmallMLP``) first, then ``basicts.models.<name>``."""
    from fredpipe.models import MODELS

    if name in MODELS:
        return MODELS[name]
    try:
        mod = importlib.import_module(f"basicts.models.{name}")
        return getattr(mod, name), getattr(mod, f"{name}Config")
    except (ImportError, AttributeError) as e:
        raise ConfigError(
            f"model.name: neither fredpipe.models nor basicts.models has a model {name!r}"
        ) from e


def effective_model_params(name: str, params: dict[str, Any], input_len: int) -> dict[str, Any]:
    """Model params after fredpipe's defaults: TimeXer's patch_len defaults to min(16, input_len)."""
    out = dict(params)
    if name == "TimeXer" and "patch_len" not in out:
        out["patch_len"] = min(16, input_len)
    return out


def check_model_role(name: str, params: dict[str, Any], role: str, input_len: int) -> None:
    """Role/model compatibility (F32, F35).

    - Every key in ``params`` must be a field of ``<Model>Config``; fredpipe sets input_len,
      output_len and num_features itself.
    - ``pooled``: weights must be shared across channels, so any ``individual`` flag must be
      False. fredpipe's channel-independent models (``fredpipe.models.CHANNEL_INDEPENDENT``,
      e.g. SmallMLP) share weights by construction.
    - TimeXer: ``patch_len`` must not exceed ``input_len``.
    """
    _, cfg_cls = model_classes(name)
    fields = {f.name for f in dataclasses.fields(cfg_cls)}
    reserved = {"input_len", "output_len", "num_features"}
    bad = sorted(set(params) - fields)
    if bad:
        raise ConfigError(
            f"unknown config key(s) model.params.{bad[0]} for {name} (allowed: {sorted(fields - reserved)})"
        )
    clash = sorted(set(params) & reserved)
    if clash:
        raise ConfigError(f"model.params.{clash[0]} is set by fredpipe; remove it")
    if role == "pooled" and "individual" in fields and bool(params.get("individual", False)):
        raise ConfigError(f"role=pooled needs shared weights: {name} must have individual=False")
    from fredpipe.models import MODELS

    if name in MODELS:  # fredpipe models validate their params at construction: fail at load
        model_cls, _ = MODELS[name]
        try:
            model_cls(cfg_cls(input_len=input_len, output_len=1, num_features=1, **params))
        except (TypeError, ValueError) as e:
            raise ConfigError(f"model.params for {name}: {e}") from e
    eff = effective_model_params(name, params, input_len)
    if "patch_len" in eff and int(eff["patch_len"]) > input_len:
        raise ConfigError(f"{name}: patch_len={eff['patch_len']} exceeds input_len={input_len}")


# --------------------------------------------------------------------------------------------
# Sweep expansion and run identity
# --------------------------------------------------------------------------------------------


def _k_token(kind: str, cutoff: CutoffConfig, k: int | str | None) -> str:
    if kind == "subset":
        return "ksub"
    if kind == "derived":
        return "kder"
    if cutoff.type == "score_threshold":
        return "kthr"
    if cutoff.type == "module_default":
        return "kmod"
    return f"k{k}"


def _training_identity(training: TrainingConfig) -> dict[str, Any]:
    """Training settings in the run identity. ``stop_metric`` enters only when it is not the
    default ``mae``, so configs written before the setting existed keep their run ids."""
    d = dataclasses.asdict(training)
    if d["stop_metric"] == "mae":
        del d["stop_metric"]
    return d


def resolved_run_config(
    cfg: ExperimentConfig,
    *,
    target: str,
    selector: str,
    selector_params: dict[str, Any],
    kind: str,
    draw: int | None,
    selection_seed: int,
    k: int | str | None,
    model: str,
    input_len: int,
    seed: int,
    vintage_sha: str,
    metadata_sha: str,
) -> dict[str, Any]:
    """The fully resolved config of one run. Its SHA-256 gives ``hash8`` in the run id.

    File paths are replaced by content checksums so the hash is the same on every machine. The
    selector's source hash is included, so editing a selector gives its runs new ids (they are
    re-run instead of reused).
    """
    from fredpipe.selection.cache import selector_source_hash
    from fredpipe.selection.registry import get_selector

    d = cfg.data
    return {
        "data": {
            "vintage_sha256": vintage_sha,
            "metadata_sha256": metadata_sha,
            "target": target,
            "candidates": dataclasses.asdict(d.candidates),
            "start": str(d.start),
            "end": str(d.end),
            "train_end": str(d.train_end),
            "val_end": str(d.val_end),
            "split_ratios": d.split_ratios,
        },
        "cleaning": dataclasses.asdict(cfg.cleaning),
        "selection": {
            "selector": selector,
            "source_sha256": selector_source_hash(get_selector(selector)),
            "kind": kind,
            "params": selector_params,
            "draw": draw,
            "selection_seed": selection_seed,
            "cutoff": None
            if kind != "ranking"
            else {"type": cfg.selection.cutoff.type, "k": k, "value": cfg.selection.cutoff.value},
        },
        "dataset": {
            "role": cfg.dataset.role,
            "input_len": input_len,
            "horizons": cfg.dataset.horizons,
        },
        "model": {
            "name": model,
            "params": effective_model_params(model, cfg.model.params, input_len),
        },
        "training": _training_identity(cfg.training),
        "evaluation": dataclasses.asdict(cfg.evaluation),
        "seed": seed,
    }


SHARED_K0_SELECTOR = "target_only"  # runs k=0 once per target for every ranking selector
RANDOM_K_SELECTOR = "random_k"  # also runs at each subset/derived size (equal-size comparison)
SIZED_KINDS = ("subset", "derived")  # kinds whose size gets a matching random-k run


def needs_selection_sizes(cfg: ExperimentConfig) -> bool:
    """True when the run list depends on selection sizes: random_k is swept with top_k and at
    least one subset or derived selector is in the experiment."""
    from fredpipe.selection.registry import get_selector

    sels = cfg.selection.selector
    return (
        cfg.selection.cutoff.type == "top_k"
        and RANDOM_K_SELECTOR in sels
        and any(get_selector(s).output_kind in SIZED_KINDS for s in sels if s != SHARED_K0_SELECTOR)
    )


def expand_runs(
    cfg: ExperimentConfig,
    vintage_sha: str,
    metadata_sha: str,
    selection_sizes: dict[str, list[int | str]] | None = None,
) -> list[RunSpec]:
    """Expand the sweep into one :class:`RunSpec` per run (SPEC.md §4).

    Order: target → selector → draw → k → model → input_len → seed.
    Ranking selectors get one run per k (top_k); subset/derived selectors get one run per
    seed and ignore the cutoff (the run's ``note`` says so).

    Two sharing rules (docs/DECISIONS.md):

    - k=0 (the target alone) is the same for every ranking selector, so it runs ONCE per target
      as the ``target_only`` baseline, which the report reuses as every ranking's k=0 point.
    - ``random_k`` also runs at each size in ``selection_sizes[target]`` (number of extra columns
      of every subset and derived selection, from :func:`fredpipe.stages.selection_sizes`), so
      each of them sits next to a random-k band of the same size.
    """
    from fredpipe.selection.registry import get_selector

    runs: list[RunSpec] = []
    top_k = cfg.selection.cutoff.type == "top_k"
    has_ranking = any(get_selector(s).output_kind == "ranking" for s in cfg.selection.selector)
    share_k0 = top_k and has_ranking and 0 in cfg.selection.cutoff.k
    for target in cfg.data.targets:
        selectors = list(cfg.selection.selector)
        if share_k0 and SHARED_K0_SELECTOR not in selectors:
            selectors = [SHARED_K0_SELECTOR, *selectors]
        for sel in selectors:
            cls = get_selector(sel)
            kind = cls.output_kind
            sparams = cfg.selection.params_for(sel)
            n_draws = sparams.get("n_draws")
            draws: list[int | None] = list(range(int(n_draws))) if n_draws else [None]
            extra_ks: set[int | str] = set()
            if kind == "ranking" and top_k:
                swept = [k for k in cfg.selection.cutoff.k if not (share_k0 and k == 0)]
                if sel == RANDOM_K_SELECTOR:
                    have = {k for k in swept if isinstance(k, int)}
                    sizes = (selection_sizes or {}).get(target, [])
                    have_all = "all" in swept
                    extra_ks = {n for n in sizes if n == "all" or n > 0} - have
                    if have_all:
                        extra_ks.discard("all")
                ints = sorted({k for k in swept if isinstance(k, int)} | (extra_ks - {"all"}))
                want_all = "all" in swept or "all" in extra_ks
                ks: list[int | str | None] = ints + (["all"] if want_all else [])
                note = "k=0 shared: see target_only" if share_k0 else ""
            elif kind == "ranking":
                ks = [None]
                note = f"cutoff={cfg.selection.cutoff.type}"
            else:
                ks = [None]
                note = f"cutoff ignored ({kind})"
                if sel == SHARED_K0_SELECTOR and share_k0:
                    note = "k=0 for every ranking selector (run once, shared)"
            for draw in draws:
                sel_seed = 0 if draw is None else int(draw)
                for k in ks:
                    for mname in cfg.model.name:
                        model = resolve_model_name(mname, cfg.dataset.role)
                        for L in cfg.dataset.input_len:
                            for seed in cfg.seeds:
                                resolved = resolved_run_config(
                                    cfg,
                                    target=target,
                                    selector=sel,
                                    selector_params=sparams,
                                    kind=kind,
                                    draw=draw,
                                    selection_seed=sel_seed,
                                    k=k,
                                    model=model,
                                    input_len=L,
                                    seed=seed,
                                    vintage_sha=vintage_sha,
                                    metadata_sha=metadata_sha,
                                )
                                hash8 = sha256_json(resolved)[:8]
                                sel_tok = sel if draw is None else f"{sel}-d{draw}"
                                run_id = (
                                    f"{target}__{sel_tok}__{_k_token(kind, cfg.selection.cutoff, k)}"
                                    f"__{model}__L{L}__s{seed}__{hash8}"
                                )
                                runs.append(
                                    RunSpec(
                                        experiment=cfg.name,
                                        run_id=run_id,
                                        target=target,
                                        selector=sel,
                                        selector_params=sparams,
                                        kind=kind,
                                        draw=draw,
                                        selection_seed=sel_seed,
                                        k=k,
                                        model=model,
                                        input_len=L,
                                        seed=seed,
                                        note=(
                                            "random-k at a subset/derived size"
                                            if k in extra_ks
                                            else note
                                        ),
                                        resolved=resolved,
                                    )
                                )
    ids = [r.run_id for r in runs]
    if len(set(ids)) != len(ids):  # pragma: no cover - would indicate a hashing bug
        raise RuntimeError("duplicate run ids in sweep expansion")
    return runs


def run_table(runs: list[RunSpec]) -> pd.DataFrame:
    """The run list as a table (written to run_list.csv and printed by --dry-run)."""
    t = pd.DataFrame(
        [
            {
                "run_id": r.run_id,
                "target": r.target,
                "selector": r.selector,
                "draw": r.draw,
                "kind": r.kind,
                "k": r.k,
                "model": r.model,
                "input_len": r.input_len,
                "seed": r.seed,
                "note": r.note,
            }
            for r in runs
        ],
        columns=[
            "run_id",
            "target",
            "selector",
            "draw",
            "kind",
            "k",
            "model",
            "input_len",
            "seed",
            "note",
        ],
    )
    t["draw"] = t["draw"].astype("Int64")
    return t
