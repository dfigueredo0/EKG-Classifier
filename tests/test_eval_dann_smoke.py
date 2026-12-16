"""Smoke test: eval_dann on a synthetic processed index and a synthetic DANN checkpoint."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from ekgclf.data.splitter import load_index, split_index
from ekgclf.models.domain_adapt import DomainAdaptationModel, DomainAdversarialNN
from ekgclf.models.head_multilabel import MultiLabelHead
from ekgclf.settings import DataConfig, ModelConfig, load_yaml
from ekgclf.training_utils import build_feature_extractor

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_index(proc_dir: Path, name: str, source: str, n_patients: int, rng) -> None:
    entries = []
    for p in range(n_patients):
        for r, labels in enumerate((["A"], ["B"])):
            npz = proc_dir / f"{source}_{p}_{r}.npz"
            np.savez(npz, signals=rng.standard_normal((256, 12)).astype(np.float32))
            entries.append(
                {"npz": str(npz), "labels": labels, "patient_id": str(p), "source": source}
            )
    (proc_dir / name).write_text(json.dumps(entries))


def _write_checkpoint(ckpt_dir: Path, labels_map: dict[str, int]) -> None:
    model_cfg = ModelConfig(**load_yaml(REPO_ROOT / "configs" / "model.yaml"))
    model = DomainAdaptationModel(
        build_feature_extractor(model_cfg),
        MultiLabelHead(in_features=256, num_classes=len(labels_map)),
        DomainAdversarialNN(in_features=256, hidden=128),
    )
    ckpt_dir.mkdir()
    torch.save(
        {"epoch": 1, "model": model.state_dict(), "labels_map": labels_map},
        ckpt_dir / "best_dann.pt",
    )


def test_eval_dann_writes_one_row_per_test_sample(tmp_path: Path):
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    rng = np.random.default_rng(0)
    _write_index(proc_dir, "ptbxl_index.json", "ptbxl", 8, rng)
    _write_index(proc_dir, "mitbih_index.json", "mitbih", 4, rng)
    ckpt_dir = tmp_path / "ckpt"
    _write_checkpoint(ckpt_dir, {"A": 0, "B": 1})

    run_dir = tmp_path / "run"
    env = {**os.environ, "PROCESSED": str(proc_dir)}
    cmd = [
        sys.executable, "-m", "ekgclf.eval_dann",
        f"trainer.checkpoint_dir={ckpt_dir}",
        "data.num_workers=0",
        f"hydra.run.dir={run_dir}",
        "hydra.job.chdir=true",
    ]
    proc = subprocess.run(cmd, check=False, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-4000:]

    data_cfg = DataConfig(**load_yaml(REPO_ROOT / "configs" / "data.yaml"))
    index = load_index(proc_dir)
    test_idx = split_index(index, data_cfg.split).test
    assert test_idx

    with open(run_dir / "reports" / "dann_test_predictions.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(test_idx)
    for row, i in zip(rows, test_idx):
        meta = index[i]
        assert row["npz"] == meta["npz"]
        assert row["domain"] == meta["source"]
        assert row["true_labels"] == ";".join(meta["labels"])
        assert set(row["pred_labels"].split(";")) <= {"", "A", "B"}
        assert all(0.0 <= float(row[f"conf_{lab}"]) <= 1.0 for lab in ("A", "B"))

    metrics = json.loads((run_dir / "reports" / "dann_metrics.json").read_text())
    assert {"macro_auroc", "macro_f1", "n_test"} <= metrics.keys()
    assert metrics["n_test"] == len(test_idx)
