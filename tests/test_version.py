"""Version consistency: the VERSION file is the single source of truth.

The version literal lives in two places (VERSION and rag.__init__); this test
makes any drift fail CI instead of shipping a mismatched release. pyproject
reads the VERSION file dynamically, so it has no version literal of its own.
"""
import re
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


def test_chart_appversion_matches_version():
    """Chart appVersion drives the default image tag; drift ships old images."""
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    chart = (ROOT / "deploy" / "k8s" / "Chart.yaml").read_text(encoding="utf-8")
    match = re.search(r'^appVersion:\s*"?([^"\s]+)"?\s*$', chart, re.MULTILINE)
    assert match is not None, "deploy/k8s/Chart.yaml: appVersion line not found"
    assert match.group(1) == version, (
        f"Chart.yaml appVersion {match.group(1)!r} != VERSION {version!r}; "
        "helm would pull stale images by default"
    )