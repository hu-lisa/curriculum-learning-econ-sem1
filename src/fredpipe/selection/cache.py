"""On-disk cache of selector outputs (F16; SPEC.md §4–5).

``outputs/cache/selection/<cache_key>.json`` holds the :class:`SelectionResult`. A ``derived``
selector also needs its fitted state for ``transform()``, so its fitted object is pickled next to
the JSON as ``<cache_key>.pkl``.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.utils.hashing import sha256_json


def selection_cache_key(
    *,
    vintage_sha: str,
    inp: SelectionInput,
    cleaning: dict[str, Any],
    selector: BaseSelector,
    selection_seed: int,
) -> str:
    """SHA-256 of (vintage checksum, target, candidate list, train dates, cleaning config,
    selector name, ``cache_key_params()``, selection seed)."""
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
