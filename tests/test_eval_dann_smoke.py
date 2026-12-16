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


def _write_index(proc_dir, name, source, n_patients, rng, label_sets=(["A"], ["B"])) -> None:
    entries = []
    for p in range(n_patients):
        for r, labels in enumerate(label_sets):
            npz = proc_dir / f"{source}_{p}_{r}.npz"
            np.savez(npz, signals=rng.standard_normal((256, 12)).astype(np.float32))
            # Relative to the launch dir, as preprocessing writes them
            rel = f"{proc_dir.name}/{npz.name}"
            entries.append({"npz": rel, "labels": labels, "patient_id": str(p), "source": source})
    (proc_dir / name).write_text(json.dumps(entries))


def _write_checkpoint(ckpt_dir: Path, labels_map: dict[str, int]) -> None:
    model_cfg = ModelConfig(**load_yaml(REPO_ROOT / "configs" / "model.yaml"))
    model = DomainAdaptationModel(
        build_feature_extractor(model_cfg),
        MultiLabelHead(in_features=256, num_classes=len(labels_map)),
        DomainAdversarialNN(in_features=256, hidden=128),
    )
    # Every label certain: sigmoid gives ~1.0 each, softmax would split it, argmax would pick one.
    with torch.no_grad():
        model.cls_head.fc.weight.zero_()
        model.cls_head.fc.bias.fill_(20.0)
    ckpt_dir.mkdir()
    torch.save(
        {"epoch": 1, "model": model.state_dict(), "labels_map": labels_map},
        ckpt_dir / "best_dann.pt",
    )


def _strict_json(path: Path) -> dict:
    def reject(token):
        raise ValueError(f"not valid JSON: {token}")

    return json.loads(path.read_text(), parse_constant=reject)


def _run_eval(tmp_path: Path, proc_dir: Path, ckpt_dir: Path) -> Path:
    """Launch from tmp_path with the repo's relative defaults: configs/, data path, npz paths."""
    run_dir = tmp_path / "run"
    (tmp_path / "configs").symlink_to(REPO_ROOT / "configs")
    env = {**os.environ, "PROCESSED": proc_dir.name}
    cmd = [
        sys.executable, "-m", "ekgclf.eval_dann",
        f"trainer.checkpoint_dir={ckpt_dir}",
        "data.num_workers=0",
        f"hydra.run.dir={run_dir}",
    ]
    proc = subprocess.run(
        cmd, check=False, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return run_dir / "reports"


def test_eval_dann_writes_one_row_per_test_sample(tmp_path: Path):
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    rng = np.random.default_rng(0)
    _write_index(proc_dir, "ptbxl_index.json", "ptbxl", 8, rng)
    _write_index(proc_dir, "mitbih_index.json", "mitbih", 4, rng)
    ckpt_dir = tmp_path / "ckpt"
    _write_checkpoint(ckpt_dir, {"A": 0, "B": 1})

    reports = _run_eval(tmp_path, proc_dir, ckpt_dir)

    data_cfg = DataConfig(**load_yaml(REPO_ROOT / "configs" / "data.yaml"))
    index = load_index(proc_dir)  # absolute here; the npz entries inside stay relative
    test_idx = split_index(index, data_cfg.split).test
    assert test_idx

    with open(reports / "dann_test_predictions.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(test_idx)
    for row, i in zip(rows, test_idx):
        meta = index[i]
        assert row["npz"] == meta["npz"]
        assert row["domain"] == meta["source"]
        assert row["true_labels"] == ";".join(meta["labels"])
        assert row["pred_labels"] == "A;B"
        assert all(0.99 < float(row[f"conf_{lab}"]) <= 1.0 for lab in ("A", "B"))

    metrics = _strict_json(reports / "dann_metrics.json")
    assert metrics["n_test"] == len(test_idx)
    assert 0.0 <= metrics["macro_auroc"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_eval_dann_reports_auroc_as_null_but_scores_f1_on_a_single_class_test_set(
    tmp_path: Path,
):
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir()
    rng = np.random.default_rng(0)
    _write_index(proc_dir, "ptbxl_index.json", "ptbxl", 12, rng, label_sets=(["A"],))
    ckpt_dir = tmp_path / "ckpt"
    _write_checkpoint(ckpt_dir, {"A": 0})

    reports = _run_eval(tmp_path, proc_dir, ckpt_dir)

    metrics = _strict_json(reports / "dann_metrics.json")
    assert metrics["macro_auroc"] is None  # AUROC needs both classes
    assert metrics["macro_f1"] == 1.0  # every "A" is true and predicted
