# EKG-Classifier

Multi-label ECG classification (PTB-XL, MIT-BIH) with a domain-adversarial ResNet1D. Python 3.11; package `ekgclf` under `src/`; tests under `tests/` use synthetic data, never the datasets.

- Gate: `harness run` runs `.talos/checks.yaml` (`test`: pytest; `lint`: `ruff check .`, ungated until the code is lint-clean). Green before you hand back; the `harness` skill says how to read the verdict.
- Environment: the Talos sandbox has torch (CPU) and the dependencies in a venv on `PATH`; `uv pip install -e .` picks up a dependency you add to `pyproject.toml`. On the host: `uv venv -p 3.11 && uv pip install -e . torch pytest ruff --extra-index-url https://download.pytorch.org/whl/cpu`.
- Branches: GitFlow. Production branch `main`, integration branch `development`; cut `feature/<n>-<slug>` from `development`, PR into `development`.
- Work: GitHub issues; `ready-for-agent` ones are run by Talos (`.talos/run.yaml`).
- Datasets, checkpoints under `checkpoints/` and MLflow runs are not yours to change unless the issue says so.
