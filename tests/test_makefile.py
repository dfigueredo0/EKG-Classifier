import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = (ROOT / "Makefile").read_text()


def _recipes() -> dict[str, list[str]]:
    recipes: dict[str, list[str]] = {}
    current = None
    for line in MAKEFILE.splitlines():
        if line.startswith("\t") and current:
            recipes[current].append(line.strip())
        elif m := re.match(r"^([\w-]+):(?!=)", line):
            current = m.group(1)
            recipes[current] = []
    return recipes


def _phony() -> list[str]:
    return re.search(r"^\.PHONY:(.*)$", MAKEFILE, re.MULTILINE).group(1).split()


def test_every_phony_name_has_a_target():
    assert set(_phony()) - set(_recipes()) == set()


def test_make_test_runs_the_harness_test_check_in_the_uv_env():
    checks = yaml.safe_load((ROOT / ".talos/checks.yaml").read_text())["checks"]
    test_check = next(c for c in checks if c["name"] == "test")
    assert _recipes()["test"] == ["uv run " + " ".join(test_check["run"])]


def test_serve_starts_the_api_with_uvicorn():
    assert _recipes()["serve"] == ["uv run uvicorn ekgclf.api.app:app"]


def test_no_tools_the_project_does_not_use():
    for tool in ("poetry", "pre-commit", "isort"):
        assert tool not in MAKEFILE
