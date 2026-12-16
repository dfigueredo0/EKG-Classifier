.PHONY: setup lint format test train eval explain mlflow serve

setup:
	uv sync

lint:
	uv run ruff check .

format:
	uv run ruff format .

test:
	uv run python -m pytest -q

train:
	uv run python -m ekgclf.train

eval:
	uv run python -m ekgclf.eval

explain:
	uv run python -m ekgclf.explain

mlflow:
	uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns.db --default-artifact-root ./mlruns

serve:
	uv run uvicorn ekgclf.api.app:app
