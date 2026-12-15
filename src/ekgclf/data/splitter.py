from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np

from ekgclf.settings import DataConfig, validate_splits


@dataclass
class SplitIndices:
    train: List[int]
    val: List[int]
    test: List[int]

def patient_level_split(patient_ids: Iterable, train: float, val: float, test: float, seed: int) -> SplitIndices:
    """Deterministic patient-level split; prevents leakage."""
    ids = np.array(sorted(set(patient_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * train))
    n_val = int(round(n * val))
    n_test = n - n_train - n_val
    train_ids = set(ids[:n_train].tolist())
    val_ids = set(ids[n_train : n_train + n_val].tolist())
    test_ids = set(ids[n_train + n_val :].tolist())
    # Map back to indices
    pid_list = list(patient_ids)
    idx_train, idx_val, idx_test = [], [], []
    for i, p in enumerate(pid_list):
        if p in train_ids:
            idx_train.append(i)
        elif p in val_ids:
            idx_val.append(i)
        elif p in test_ids:
            idx_test.append(i)
    return SplitIndices(idx_train, idx_val, idx_test)


def load_index(processed_dir: str | Path) -> list[dict]:
    """PTB-XL index followed by the MIT-BIH index (if present), each record tagged with its `source`.

    Every script that splits must load through here: the split depends on the exact set of patients.
    """
    proc_dir = Path(processed_dir)
    ptb_path = proc_dir / "ptbxl_index.json"
    mit_path = proc_dir / "mitbih_index.json"
    if not ptb_path.exists():
        raise FileNotFoundError(f"Missing processed index at {ptb_path}")

    index = []
    for path, source in ((ptb_path, "ptbxl"), (mit_path, "mitbih")):
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
        for m in records:
            m.setdefault("source", source)
        index.extend(records)
    if not index:
        raise RuntimeError(f"No samples found in the processed indexes under {proc_dir}")
    return index


def split_index(index: list[dict], data_cfg: DataConfig) -> SplitIndices:
    """The one train/val/test split, keyed on `source:patient_id`, seed and fractions from `data.yaml` `split`."""
    validate_splits(data_cfg)
    s = data_cfg.split
    pids = [f'{m["source"]}:{m["patient_id"]}' for m in index]
    return patient_level_split(pids, train=s.train, val=s.val, test=s.test, seed=s.seed)
