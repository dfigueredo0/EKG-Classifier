from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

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


def load_index(processed_dir) -> list[dict]:
    """PTB-XL index followed by MIT-BIH (if present), each record tagged with its source.

    Same order and tagging train uses, so ``split_index`` gives the same split everywhere.
    """
    import json
    from pathlib import Path

    proc = Path(processed_dir)
    index: list[dict] = []
    for name, source, required in (("ptbxl_index.json", "ptbxl", True), ("mitbih_index.json", "mitbih", False)):
        path = proc / name
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Missing processed index at {path}")
            continue
        with open(path, "r", encoding="utf-8") as f:
            recs = json.load(f)
        for m in recs:
            m.setdefault("source", source)
        index += recs
    return index


def split_index(index: list[dict], split_cfg) -> SplitIndices:
    """Single patient-level split used by train, eval and explain.

    Keys on ``source:patient_id`` (ids collide across datasets); seed and
    fractions come from ``configs/data.yaml`` ``split``.
    """
    total = split_cfg.train + split_cfg.val + split_cfg.test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0 (got {total})")
    keys = [f'{m.get("source", "unk")}:{m["patient_id"]}' for m in index]
    return patient_level_split(
        keys, train=split_cfg.train, val=split_cfg.val, test=split_cfg.test, seed=split_cfg.seed
    )
