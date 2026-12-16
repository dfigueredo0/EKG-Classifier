# EKG-Classifier

Multi-label ECG classification (PTB-XL, MIT-BIH) with a domain-adversarial ResNet1D. Python 3.11; package `ekgclf` under `src/`; tests under `tests/` use synthetic data, never the datasets.

- Gate: `harness run` runs `.talos/checks.yaml` (`test`: pytest; `lint`: `ruff check .`; both gated). Green before you hand back; the `harness` skill says how to read the verdict.
- Environment: the Talos sandbox has torch (CPU) and the dependencies in a venv on `PATH`; its packages come from `uv.lock` (the sandbox start runs `uv sync --frozen --active` into that venv). To add a dependency, add it to `pyproject.toml`, run `uv sync --active` (it re-locks and installs into that venv; without `--active` it builds a stray `./.venv` that `harness run` doesn't use) and commit `uv.lock`. On the host: `uv sync` (torch CPU build and dev tools included).
- Branches: GitFlow. Production branch `main`, integration branch `development`; cut `feature/<n>-<slug>` from `development`, PR into `development`.
- Work: GitHub issues; `ready-for-agent` ones are run by Talos (`.talos/run.yaml`).
- Datasets, checkpoints under `checkpoints/` and MLflow runs are not yours to change unless the issue says so.
