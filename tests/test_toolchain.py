"""The environment that runs the gate must match uv.lock, or the sandbox and CI disagree."""

import tomllib
from importlib.metadata import version
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "uv.lock"


def test_installed_ruff_is_the_locked_one():
    packages = tomllib.loads(LOCK.read_text())["package"]
    locked = next(p["version"] for p in packages if p["name"] == "ruff")
    assert version("ruff") == locked
