"""Evaluate the DANN checkpoint on the test split training held out.

Writes ``reports/dann_test_predictions.csv`` (one row per test sample) and
``reports/dann_metrics.json`` in the Hydra run directory.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from ekgclf.data.splitter import load_index, split_index
from ekgclf.metrics import auroc_per_label, f1_per_label
from ekgclf.run_dann_demo import build_model_and_labels
from ekgclf.settings import DataConfig, load_yaml, setup_logging
from ekgclf.train_dann import EKGDomainDataset
from ekgclf.training_utils import config_num_workers

LOGGER = logging.getLogger("ekgclf.eval_dann")
THRESHOLD = 0.5


def _defined(x: float) -> float | None:
    """NaN (no label had both classes in the test set) becomes JSON null."""
    return None if math.isnan(x) else x


@hydra.main(version_base=None, config_path="../../configs", config_name="train_dann")
@torch.no_grad()
def main(cfg: DictConfig):
    cfg_root = Path(get_original_cwd())
    setup_logging(cfg_root / "configs" / "logging.yaml")
    data_cfg = DataConfig(**load_yaml(cfg_root / "configs" / "data.yaml"))

    # Same combined index and patient split as train_dann
    index = load_index(data_cfg.paths.processed)
    test_meta = [index[i] for i in split_index(index, data_cfg.split).test]
    if not test_meta:
        raise ValueError("The test split is empty: too few patients for the configured fractions.")

    ckpt_path = Path(cfg.trainer.checkpoint_dir)
    if not ckpt_path.is_absolute():
        ckpt_path = cfg_root / ckpt_path
    model, labels_map = build_model_and_labels(
        ckpt_path / "best_dann.pt", cfg_root / "configs" / "model.yaml"
    )
    label_names = sorted(labels_map, key=labels_map.get)

    dl = DataLoader(
        EKGDomainDataset(test_meta, labels_map),
        batch_size=getattr(getattr(cfg, "eval", None), "batch_size", 256),
        shuffle=False,
        num_workers=config_num_workers(cfg, default=0),
    )
    ys, ps = [], []
    for xb, yb, _ in dl:
        logits_y, _ = model(xb, lambda_grl=0.0)
        ps.append(torch.sigmoid(logits_y).numpy())
        ys.append(yb.numpy())
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)
    y_pred = (probs >= THRESHOLD).astype(int)

    reports = Path(HydraConfig.get().runtime.output_dir) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / "dann_test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["npz", "domain", "true_labels", "pred_labels", *(f"conf_{n}" for n in label_names)]
        )
        for meta, pred, prob in zip(test_meta, y_pred, probs):
            writer.writerow([
                meta["npz"],
                meta["source"],
                ";".join(meta["labels"]),
                ";".join(n for n, p in zip(label_names, pred) if p),
                *(f"{p:.6f}" for p in prob),
            ])

    metrics = {
        "n_test": len(test_meta),
        "threshold": THRESHOLD,
        "macro_auroc": _defined(auroc_per_label(y_true, probs)["macro"]),
        "macro_f1": _defined(f1_per_label(y_true, y_pred)["macro"]),
    }
    (reports / "dann_metrics.json").write_text(json.dumps(metrics, indent=2))
    LOGGER.info("DANN test metrics: %s", metrics)


if __name__ == "__main__":
    main()
