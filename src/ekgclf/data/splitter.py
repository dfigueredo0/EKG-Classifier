from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, List

import numpy as np

if TYPE_CHECKING:
    from ekgclf.settings import Split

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
    """Load the processed PTB-XL index plus the MIT-BIH one when present.

    Every entry gets a ``source``. Training, evaluation and explanation must all
    split this same combined index: splitting a subset (e.g. PTB-XL only)
    reshuffles the patients and puts training patients in the test set.
    """
    proc_dir = Path(processed_dir)
    ptb_idx_path = proc_dir / "ptbxl_index.json"
    mit_idx_path = proc_dir / "mitbih_index.json"
    if not ptb_idx_path.exists():
        raise FileNotFoundError(f"Missing processed index at {ptb_idx_path}")

    with open(ptb_idx_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    for m in index:
        m.setdefault("source", "ptbxl")

    if mit_idx_path.exists():
        with open(mit_idx_path, "r", encoding="utf-8") as f:
            mit_index = json.load(f)
        for m in mit_index:
            m.setdefault("source", "mitbih")
        index += mit_index

    if len(index) == 0:
        raise RuntimeError(f"No samples found in the processed indexes under {proc_dir}")
    return index

def patient_key(meta: dict) -> str:
    """Patient identity across datasets: ids are only unique within a source."""
    return f'{meta.get("source", "unk")}:{meta["patient_id"]}'

def split_index(index: list[dict], split_cfg: Split) -> SplitIndices:
    """The one train/val/test split of ``index``, used by every entrypoint.

    Keys on ``source:patient_id``; seed and fractions come from the ``split``
    section of ``configs/data.yaml``.
    """
    from ekgclf.settings import validate_splits

    validate_splits(split_cfg)
    pids = [patient_key(m) for m in index]
    return patient_level_split(
        pids, train=split_cfg.train, val=split_cfg.val, test=split_cfg.test, seed=split_cfg.seed
    )
