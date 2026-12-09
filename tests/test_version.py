"""Version consistency: the VERSION file is the single source of truth.

The version literal lives in two places (VERSION and rag.__init__); this test
makes any drift fail CI instead of shipping a mismatched release. pyproject
reads the VERSION file dynamically, so it has no version literal of its own.
"""
import tomllib
from pathlib import Path

import rag

ROOT = Path(__file__).resolve().parent.parent


def test_version_file_matches_package():
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert rag.__version__ == version


def test_pyproject_reads_version_file():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" in data["project"].get("dynamic", [])
    dynamic = data["tool"]["setuptools"]["dynamic"]["version"]
    assert dynamic["file"] == ["VERSION"]