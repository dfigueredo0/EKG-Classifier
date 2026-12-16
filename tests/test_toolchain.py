"""The ruff that runs the gate must be the one in uv.lock, or the sandbox and CI disagree."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "uv.lock"
RUN = ROOT / ".talos" / "run.yaml"


def test_installed_ruff_is_the_locked_one():
    packages = tomllib.loads(LOCK.read_text())["package"]
    locked = next(p["version"] for p in packages if p["name"] == "ruff")
    assert version("ruff") == locked


def test_sandbox_start_syncs_the_venv_on_path():
    # Images without UV_PROJECT_ENVIRONMENT would otherwise sync into a new
    # ./.venv and leave $VIRTUAL_ENV (the venv on PATH) without ekgclf.
    hooks = yaml.safe_load(RUN.read_text())["hooks"]["sandbox"]["onSandboxReady"]
    syncs = [h["command"].split() for h in hooks if h["command"].startswith("uv sync")]
    assert syncs, "no uv sync at sandbox start"
    assert all("--active" in cmd and "--frozen" in cmd for cmd in syncs)
