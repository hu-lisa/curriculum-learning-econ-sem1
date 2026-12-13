"""Selector contract (SPEC.md §3.2, F12).

A selector answers one question: *what extra data goes into training alongside the target?*
It returns one of three output kinds:

- ``ranking``: existing series in order, best first. The pipeline applies the shared cutoff.
- ``subset``: a set of existing series. Used as-is; the cutoff is ignored.
- ``derived``: names of new columns, built by :meth:`BaseSelector.transform` from what
  :meth:`BaseSelector.select` fitted on training months.

Selectors only ever see training months: the single route from a :class:`~fredpipe.data.panel.Panel`
to a selector is :func:`make_selection_input`, which truncates at ``train_end``.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import pandas as pd

from fredpipe.utils.hashing import to_jsonable

if TYPE_CHECKING:
    from fredpipe.data.panel import Panel

Kind = Literal["ranking", "subset", "derived"]
VALID_KINDS: tuple[str, ...] = ("ranking", "subset", "derived")


@dataclass(frozen=True, eq=False)
class SelectionInput:
    """Everything a selector may use. All frames hold TRAINING MONTHS ONLY."""

    target: str
    candidates: list[str]  # target is never in this list
    levels: pd.DataFrame  # raw levels, training months only, target + candidates
    transformed: pd.DataFrame  # tcode-transformed and cleaned, training months only
    metadata: pd.DataFrame  # index = mnemonic; description, group_id, group_name, tcode
    train_start: pd.Period
    train_end: pd.Period
    seed: int


@dataclass
class SelectionResult:
    """What a selector returns. See SPEC.md §3.2 for the meaning of each field per kind."""

    kind: Kind
    selected: list[str]
    scores: pd.Series | None = None
    higher_is_better: bool | None = None
    clusters: dict[str, int] | None = None
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation (scores become a ``{mnemonic: value}`` mapping)."""
        return {
            "kind": self.kind,
            "selected": list(self.selected),
            "scores": None if self.scores is None else to_jsonable(self.scores),
            "higher_is_better": self.higher_is_better,
            "clusters": None if self.clusters is None else to_jsonable(self.clusters),
            "diagnostics": to_jsonable(self.diagnostics),
        }

    def to_json(self) -> str:
        """Serialise to a JSON string (raises if anything is not JSON-serialisable)."""
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SelectionResult:
        """Inverse of :meth:`to_dict`."""
        scores = d.get("scores")
        return cls(
            kind=d["kind"],
            selected=list(d["selected"]),
            scores=None if scores is None else pd.Series(scores, dtype=float),
            higher_is_better=d.get("higher_is_better"),
            clusters=d.get("clusters"),
            diagnostics=d.get("diagnostics") or {},
        )


class BaseSelector(ABC):
    """Base class for every selector.

    Subclasses set three class attributes and implement :meth:`select`:

    - ``output_kind``: ``"ranking"``, ``"subset"`` or ``"derived"``. The pipeline needs it
      *before* running the selector to build the run list (ranking → one run per k).
    - ``default_params``: every parameter the selector accepts, with its default. Unknown
      parameters in the YAML are an error.
    - ``views``: data views the selector reads (documentation; both views are always provided).

    A parameter named ``n_draws`` makes the selector stochastic: the pipeline runs it once per
    draw, passing ``seed = draw``, and each draw gets its own runs (like ``random_k``).
    """

    name: ClassVar[str] = ""
    output_kind: ClassVar[Kind]
    views: ClassVar[tuple[str, ...]] = ("transformed",)
    default_params: ClassVar[dict[str, Any]] = {}

    def __init__(self, **params: Any) -> None:
        unknown = sorted(set(params) - set(self.default_params))
        if unknown:
            raise ValueError(
                f"selector {self.name!r} got unknown parameter(s) {unknown}; "
                f"allowed: {sorted(self.default_params)}"
            )
        self.params: dict[str, Any] = {**self.default_params, **params}

    @abstractmethod
    def select(self, inp: SelectionInput) -> SelectionResult:
        """Choose the extra training data. ``inp`` holds training months only."""

    def transform(self, levels: pd.DataFrame, transformed: pd.DataFrame) -> pd.DataFrame:
        """Required only for kind='derived'. Receives ALL months; must return the new columns for
        all months using only what was fitted in select() (e.g. PCA loadings fitted on train).
        Value at month t may depend only on data at months <= t."""
        raise NotImplementedError(f"selector {self.name!r} does not implement transform()")

    def save_artifacts(  # noqa: B027  (optional hook: the default does nothing)
        self, inp: SelectionInput, result: SelectionResult, out_dir: Path
    ) -> None:
        """Optional: write plots / matrices / coefficients into out_dir."""

    def cache_key_params(self) -> dict[str, Any]:
        """Parameters that affect the output (default: all of them). Part of the cache key."""
        return dict(self.params)


def ranking_from_scores(scores: pd.Series, higher_is_better: bool) -> list[str]:
    """Sort mnemonics best first; ties are broken by mnemonic, alphabetically.

    NaN scores are not allowed (decide what they mean inside your selector).
    """
    if scores.isna().any():
        bad = list(scores.index[scores.isna()])
        raise ValueError(f"ranking_from_scores got NaN scores for {bad}")
    df = pd.DataFrame({"m": [str(i) for i in scores.index], "s": scores.to_numpy(dtype=float)})
    df = df.sort_values(["s", "m"], ascending=[not higher_is_better, True], kind="mergesort")
    return df["m"].tolist()


def make_selection_input(panel: Panel, seed: int = 0) -> SelectionInput:
    """Build the :class:`SelectionInput` for ``panel``: the ONLY route from a Panel to a selector.

    Both views are truncated to training months via :meth:`Panel.train_only`, so a selector can
    never see validation or test data.
    """
    tp = panel.train_only()
    train_start, train_end = tp.train
    for name, df in (("levels", tp.levels), ("transformed", tp.transformed)):
        if len(df.index) and df.index.max() > train_end:
            raise AssertionError(f"{name} view extends past train_end; truncation failed")
    candidates = [c for c in tp.transformed.columns if c != tp.target]
    return SelectionInput(
        target=tp.target,
        candidates=candidates,
        levels=tp.levels.copy(),
        transformed=tp.transformed.copy(),
        metadata=tp.metadata.copy(),
        train_start=train_start,
        train_end=train_end,
        seed=int(seed),
    )


def validate_result(
    result: SelectionResult,
    inp: SelectionInput,
    selector: BaseSelector | None = None,
    known_mnemonics: set[str] | None = None,
) -> None:
    """Check a :class:`SelectionResult` against the contract (SPEC.md §3.2 / §6).

    Raises ``ValueError`` with a precise message on the first violation.
    """
    if result.kind not in VALID_KINDS:
        raise ValueError(f"invalid kind {result.kind!r}; must be one of {VALID_KINDS}")
    if selector is not None and result.kind != selector.output_kind:
        raise ValueError(
            f"selector {selector.name!r} declares output_kind={selector.output_kind!r} "
            f"but returned kind={result.kind!r}"
        )
    if inp.target in result.selected:
        raise ValueError("the target must never be in `selected`")
    if len(set(result.selected)) != len(result.selected):
        raise ValueError("`selected` contains duplicates")
    if result.kind in ("ranking", "subset"):
        extra = [s for s in result.selected if s not in set(inp.candidates)]
        if extra:
            raise ValueError(f"`selected` holds non-candidates: {extra[:5]}")
    else:  # derived
        if not result.selected:
            raise ValueError("a derived result must name at least one new column")
        clash = set(result.selected) & (
            set(inp.candidates) | {inp.target} | (known_mnemonics or set())
        )
        if clash:
            raise ValueError(f"derived column names clash with FRED-MD mnemonics: {sorted(clash)}")
    if result.scores is not None:
        if not isinstance(result.scores, pd.Series):
            raise ValueError("`scores` must be a pandas Series indexed by mnemonic")
        vals = result.scores.to_numpy(dtype=float)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("`scores` must be finite")
        if result.kind != "derived":
            bad = set(result.scores.index) - set(inp.candidates)
            if bad:
                raise ValueError(
                    f"`scores` index must be a subset of candidates; extra {sorted(bad)[:5]}"
                )
    result.to_json()  # raises TypeError/ValueError if not JSON-serialisable
