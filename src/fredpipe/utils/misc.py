"""Logging, seeding, git commit lookup and package-version helpers."""

from __future__ import annotations

import logging
import random
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np

_LOGGER_NAME = "fredpipe"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a ``fredpipe`` logger (configured once with a simple stream handler)."""
    root = logging.getLogger(_LOGGER_NAME)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return root if name is None else root.getChild(name)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def git_commit(repo_dir: str | Path | None = None) -> str:
    """Return the current git commit hash (with ``-dirty`` if there are uncommitted changes).

    Returns ``"unknown"`` outside a git repository.
    """
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_versions(
    names: tuple[str, ...] = ("fredpipe", "basicts", "torch", "numpy", "pandas"),
) -> dict:
    """Installed versions of the packages that affect results."""
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out
