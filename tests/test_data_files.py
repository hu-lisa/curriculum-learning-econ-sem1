"""Committed data and docs are complete: everyone runs on identical files, and doc references
resolve."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fredpipe.config import load_config
from fredpipe.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[1]
CONFIGS = [
    REPO / "configs" / "defaults.yaml",
    *sorted((REPO / "configs" / "experiments").glob("*.yaml")),
]
DOCS = [
    REPO / "README.md",
    *sorted((REPO / "docs").glob("*.md")),
    REPO / "data" / "raw" / "README.md",
]


def _vintage(path: Path) -> Path:
    if path.name == "defaults.yaml":
        return REPO / yaml.safe_load(path.read_text())["data"]["vintage"]
    return load_config(path).data.vintage_path


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.name)
def test_every_config_vintage_is_present_and_committable(config):
    vintage = _vintage(config)
    assert vintage.exists(), f"{config.name} uses {vintage}, which is not in the repo"
    assert len(sha256_file(vintage)) == 64
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    ignored = (
        subprocess.run(
            ["git", "check-ignore", "-q", str(vintage.relative_to(REPO))], cwd=REPO
        ).returncode
        == 0
    )
    assert not ignored, (
        f"{vintage.relative_to(REPO)} is used by {config.name} but ignored by .gitignore: "
        "add a '!data/raw/<file>' line (see data/raw/README.md)"
    )


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_markdown_files_named_in_docs_exist(doc):
    names = set(re.findall(r"`([\w./ -]+\.md)`", doc.read_text()))
    existing = {p.name for p in REPO.rglob("*.md") if ".venv" not in p.parts}
    missing = sorted(n for n in names if Path(n).name not in existing)
    assert not missing, f"{doc.name} names {missing}, which do not exist"


def test_indicator_roles_match_the_committed_vintage():
    """E7(ii): every leading/coincident mnemonic is a column of the vintage the DTW config uses."""
    from fredpipe.data.load import load_vintage

    roles = pd.read_csv(REPO / "data" / "metadata" / "indicator_roles.csv", dtype=str)
    assert list(roles.columns) == ["mnemonic", "role", "source"]
    assert set(roles["role"]) == {"leading", "coincident"}
    assert roles["source"].str.contains("approximate").all()
    cfg = load_config(REPO / "configs" / "experiments" / "main_v1_q2_indpro.yaml")
    vintage = REPO / cfg.data.vintage
    if not vintage.exists():
        pytest.skip("vintage not present")
    cols = set(load_vintage(vintage).levels.columns)
    assert set(roles["mnemonic"]) <= cols, sorted(set(roles["mnemonic"]) - cols)
