"""fredpipe's own BasicTS-compatible models.

``model.name`` is looked up here first, then in ``basicts.models``
(:func:`fredpipe.config.model_classes`). Each entry maps a name to ``(ModelClass, ConfigClass)``
following BasicTS's conventions. Models listed in ``CHANNEL_INDEPENDENT`` share one set of
weights across every series, so they are valid for the ``pooled`` role by construction.
"""

from __future__ import annotations

from fredpipe.models.small_mlp import SmallMLP, SmallMLPConfig

MODELS: dict[str, tuple[type, type]] = {"SmallMLP": (SmallMLP, SmallMLPConfig)}
CHANNEL_INDEPENDENT: frozenset[str] = frozenset({"SmallMLP"})

__all__ = ["CHANNEL_INDEPENDENT", "MODELS", "SmallMLP", "SmallMLPConfig"]
