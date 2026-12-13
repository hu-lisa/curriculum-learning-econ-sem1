"""On-disk cache of selector outputs (F16; SPEC.md §4–5).

``outputs/cache/selection/<cache_key>.json`` holds the :class:`SelectionResult`. A ``derived``
selector also needs its fitted state for ``transform()``, so its fitted object is pickled next to
the JSON as ``<cache_key>.pkl``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.utils.hashing import sha256_json

_SELECTION_DIR = Path(__file__).resolve().parent
_SHARED_DIRS = {_SELECTION_DIR, _SELECTION_DIR / "baselines"}


def selector_source_files(cls: type) -> list[Path]:
    """The source file(s) that define selector class ``cls``.

    A selector in its own sub-package of ``selection/`` (e.g. ``selection/dtw/``) is every
    ``.py`` file of that package; any other selector is the one file that defines it.
    """
    path = Path(inspect.getfile(cls)).resolve()
    pkg = path.parent
    if pkg not in _SHARED_DIRS and _SELECTION_DIR in pkg.parents:
        return sorted(pkg.rglob("*.py"))
    return [path]


def selector_source_hash(cls: type) -> str:
    """SHA-256 over the names (relative to their folder) and bytes of
    :func:`selector_source_files`, so editing a selector's code invalidates its cached results."""
    files = selector_source_files(cls)
    root = files[0].parent if len(files) == 1 else Path(inspect.getfile(cls)).resolve().parent
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(f.read_bytes() + b"\0")
    return h.hexdigest()


def selection_cache_key(
    *,
    vintage_sha: str,
    inp: SelectionInput,
    cleaning: dict[str, Any],
    selector: BaseSelector,
    selection_seed: int,
) -> str:
    """SHA-256 of (vintage checksum, target, candidate list, train dates, cleaning config,
    selector name, ``cache_key_params()``, selection seed, selector source hash)."""
    return sha256_json(
        {
            "vintage_sha256": vintage_sha,
            "target": inp.target,
            "candidates": list(inp.candidates),
            "train_start": str(inp.train_start),
            "train_end": str(inp.train_end),
            "cleaning": cleaning,
            "selector": selector.name,
            "params": selector.cache_key_params(),
            "selection_seed": int(selection_seed),
            "selector_source_sha256": selector_source_hash(type(selector)),
        }
    )


class SelectionCache:
    """Read/write cached selection results under ``root`` (usually outputs/cache/selection)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.root / f"{key}.json", self.root / f"{key}.pkl"

    def load(self, key: str, kind: str) -> tuple[SelectionResult, BaseSelector | None] | None:
        """Return ``(result, fitted_selector_or_None)`` or ``None`` on a miss.

        A derived entry without its pickled selector counts as a miss.
        """
        jpath, ppath = self._paths(key)
        if not jpath.exists():
            return None
        result = SelectionResult.from_dict(json.loads(jpath.read_text())["result"])
        if kind == "derived":
            if not ppath.exists():
                return None
            with open(ppath, "rb") as f:
                return result, pickle.load(f)
        return result, None

    def save(
        self, key: str, result: SelectionResult, selector: BaseSelector, meta: dict[str, Any]
    ) -> None:
        """Store ``result`` (and the fitted selector for derived outputs)."""
        self.root.mkdir(parents=True, exist_ok=True)
        jpath, ppath = self._paths(key)
        payload = {
            "meta": meta,
            "result": result.to_dict(),
            "created_at": pd.Timestamp.now().isoformat(),
        }
        jpath.write_text(json.dumps(payload, indent=1, allow_nan=False))
        if result.kind == "derived":
            with open(ppath, "wb") as f:
                pickle.dump(selector, f)
