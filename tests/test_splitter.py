import json
from pathlib import Path

import pytest

from ekgclf.data.splitter import load_index, patient_level_split, split_index
from ekgclf.settings import DataConfig, load_yaml


def test_patient_level_split_determinism():
    pids = [1,2,3,4,5,6,7,8,9,10]
    a = patient_level_split(pids, 0.8, 0.1, 0.1, seed=123)
    b = patient_level_split(pids, 0.8, 0.1, 0.1, seed=123)
    assert a.train == b.train and a.val == b.val and a.test == b.test


REPO = Path(__file__).resolve().parents[1]


def _write_multi_source_index(proc_dir: Path, n_patients: int = 300) -> None:
    # Patient ids overlap across sources on purpose: ptbxl patient 7 and mitbih
    # patient 7 are different people.
    ptb = [{"npz": f"p{i}_{r}.npz", "patient_id": i, "labels": ["NORM"]}
           for i in range(n_patients) for r in range(2)]
    mit = [{"npz": f"m{i}.npz", "patient_id": i, "labels": ["AFIB"]}
           for i in range(n_patients // 3)]
    (proc_dir / "ptbxl_index.json").write_text(json.dumps(ptb))
    (proc_dir / "mitbih_index.json").write_text(json.dumps(mit))


def _patients(index, idxs):
    return {f'{index[i]["source"]}:{index[i]["patient_id"]}' for i in idxs}


def test_split_from_configured_data_is_reproducible_and_leak_free(tmp_path):
    _write_multi_source_index(tmp_path)
    data_cfg = DataConfig(**load_yaml(REPO / "configs" / "data.yaml"))

    # train.py / train_dann.py and eval.py / explain.py each load and split on their own
    train_index = load_index(tmp_path)
    eval_index = load_index(tmp_path)
    train_sp = split_index(train_index, data_cfg)
    eval_sp = split_index(eval_index, data_cfg)

    assert (eval_sp.train, eval_sp.val, eval_sp.test) == (train_sp.train, train_sp.val, train_sp.test)
    assert _patients(eval_index, eval_sp.test).isdisjoint(_patients(train_index, train_sp.train))
    assert _patients(eval_index, eval_sp.val).isdisjoint(_patients(train_index, train_sp.train))
    # every record lands in exactly one split
    assert len(train_sp.train) + len(train_sp.val) + len(train_sp.test) == len(train_index)


def test_split_rejects_fractions_that_do_not_sum_to_one(tmp_path):
    _write_multi_source_index(tmp_path)
    data_cfg = DataConfig(**load_yaml(REPO / "configs" / "data.yaml"))
    data_cfg.split.test = 0.3

    with pytest.raises(ValueError, match="sum to 1"):
        split_index(load_index(tmp_path), data_cfg)


ENTRY_POINTS = ["train.py", "train_dann.py", "eval.py", "explain.py", "models/diffusion/train_diffusion.py"]


@pytest.mark.parametrize("script", ENTRY_POINTS)
def test_every_entry_point_splits_through_split_index(script):
    # The split equality above only holds if no script rolls its own split again.
    source = (REPO / "src" / "ekgclf" / script).read_text(encoding="utf-8")
    assert "split_index(index, data_cfg)" in source
    assert "load_index(data_cfg.paths.processed)" in source
    assert "patient_level_split" not in source
