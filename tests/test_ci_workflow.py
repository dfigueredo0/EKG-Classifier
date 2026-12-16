"""The CI workflow gates pull requests with the same checks as `harness run`."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text())


def _workflow() -> dict:
    return _load(".github/workflows/ci.yml")


def _run_lines(workflow: dict) -> list[str]:
    return [
        step["run"].strip()
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if "run" in step
    ]


def test_runs_on_pull_requests_into_development_and_main():
    # YAML 1.1 reads the bare key `on` as True.
    triggers = _workflow()[True]
    assert set(triggers) == {"pull_request"}
    assert set(triggers["pull_request"]["branches"]) == {"development", "main"}


def test_has_read_only_contents_permission():
    assert _workflow()["permissions"] == {"contents": "read"}


def test_installs_from_the_lockfile():
    assert "uv sync --locked" in _run_lines(_workflow())


def test_runs_every_harness_check_through_uv():
    runs = _run_lines(_workflow())
    for check in _load(".talos/checks.yaml")["checks"]:
        assert "uv run " + " ".join(check["run"]) in runs, check["name"]


def test_uses_the_sandbox_python():
    steps = [s for job in _workflow()["jobs"].values() for s in job["steps"]]
    versions = {s.get("with", {}).get("python-version") for s in steps}
    assert "3.11" in versions
