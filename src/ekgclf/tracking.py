from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import mlflow

def start_run(experiment: str, tracking_uri: str, run_name: str, tags: Dict[str, Any] | None = None):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    return mlflow.start_run(run_name=run_name, tags=tags)

def log_dict(name: str, payload: Dict[str, Any]) -> None:
    mlflow.log_text(json.dumps(payload, indent=2), f"{name}.json")
