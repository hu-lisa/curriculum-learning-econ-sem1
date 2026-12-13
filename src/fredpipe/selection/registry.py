"""Selector registry (SPEC.md §3.2, F13).

A selector module registers itself on import::

    @register_selector("my_method")
    class MySelector(BaseSelector):
        ...

``fredpipe.selection`` auto-imports every module in ``selection/`` and ``selection/baselines/``,
so adding a selector never requires editing shared code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from fredpipe.selection.base import BaseSelector

_REGISTRY: dict[str, type[BaseSelector]] = {}

T = TypeVar("T", bound="type[BaseSelector]")


def register_selector(name: str) -> Callable[[T], T]:
    """Class decorator that registers a :class:`BaseSelector` subclass under ``name``.

    The decorator also sets the class attribute ``name``. Registering two different classes
    under the same name is an error.
    """
    if not name or not name.replace("_", "").isalnum() or name != name.lower():
        raise ValueError(f"selector name must be lower_snake_case alphanumerics, got {name!r}")

    def deco(cls: T) -> T:
        from fredpipe.selection.base import VALID_KINDS, BaseSelector

        if not (isinstance(cls, type) and issubclass(cls, BaseSelector)):
            raise TypeError(f"@register_selector({name!r}) must decorate a BaseSelector subclass")
        if getattr(cls, "output_kind", None) not in VALID_KINDS:
            raise TypeError(
                f"selector {name!r} must set class attribute output_kind to one of {VALID_KINDS}"
            )
        existing = _REGISTRY.get(name)
        if existing is not None and existing.__qualname__ != cls.__qualname__:
            raise ValueError(f"selector name {name!r} is already registered by {existing!r}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def get_selector(name: str) -> type[BaseSelector]:
    """Return the selector class registered under ``name``."""
    _ensure_loaded()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown selector {name!r}; registered selectors: {sorted(_REGISTRY)}"
        ) from None


def list_selectors() -> list[str]:
    """Names of all registered selectors, sorted."""
    _ensure_loaded()
    return sorted(_REGISTRY)


def _ensure_loaded() -> None:
    # Importing the package triggers auto-import of every selector module.
    import fredpipe.selection  # noqa: F401
