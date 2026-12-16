"""Train, eval and explain must evaluate on patients the model never trained on."""

import ast
import json
from pathlib import Path

import pytest

from ekgclf.data.splitter import load_index, patient_key, split_index
from ekgclf.settings import DataConfig, Split, load_yaml

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "ekgclf"
ENTRYPOINTS = [
    SRC / "train.py",
    SRC / "train_dann.py",
    SRC / "eval.py",
    SRC / "eval_dann.py",
    SRC / "explain.py",
    SRC / "models" / "diffusion" / "train_diffusion.py",
]


def _write_multi_source_index(proc_dir: Path) -> None:
    # PTB-XL entries carry no "source" (as written by preprocessing); several
    # records per patient. MIT-BIH patient ids collide numerically with PTB-XL's.
    ptb = [
        {"npz": f"ptb_{p}_{r}.npz", "patient_id": p, "labels": ["NORM"]}
        for p in range(600)
        for r in range(1 + p % 3)
    ]
    mit = [
        {"npz": f"mit_{p}_{r}.npz", "patient_id": p, "labels": ["AFIB"], "source": "mitbih"}
        for p in range(100, 148)
        for r in range(4)
    ]
    (proc_dir / "ptbxl_index.json").write_text(json.dumps(ptb))
    (proc_dir / "mitbih_index.json").write_text(json.dumps(mit))


def _calls(path: Path, name: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
    ]


@pytest.mark.parametrize("path", ENTRYPOINTS, ids=lambda p: p.name)
def test_entrypoints_share_index_and_split(path: Path):
    assert _calls(path, "load_index") == ["load_index(data_cfg.paths.processed)"]
    assert _calls(path, "split_index") == ["split_index(index, data_cfg.split)"]
    assert _calls(path, "patient_level_split") == []


def test_eval_split_equals_train_split_and_test_is_unseen(tmp_path: Path):
    _write_multi_source_index(tmp_path)
    split_cfg = DataConfig(**load_yaml(REPO / "configs" / "data.yaml")).split

    # What train.py / train_dann.py compute ...
    train_index = load_index(tmp_path)
    train_sp = split_index(train_index, split_cfg)
    # ... and what eval.py / explain.py compute, in a separate load.
    eval_index = load_index(tmp_path)
    eval_sp = split_index(eval_index, split_cfg)

    assert eval_index == train_index
    assert eval_sp == train_sp
    assert {m["source"] for m in eval_index} == {"ptbxl", "mitbih"}

    def patients(idxs):
        return {patient_key(train_index[i]) for i in idxs}

    train_p, val_p, test_p = patients(train_sp.train), patients(train_sp.val), patients(train_sp.test)
    assert test_p and val_p
    assert not test_p & train_p
    assert not val_p & train_p
    assert not test_p & val_p
    assert len(train_sp.train) + len(train_sp.val) + len(train_sp.test) == len(train_index)


def test_split_follows_config_seed():
    index = [{"patient_id": p, "source": "ptbxl"} for p in range(200)]
    a = split_index(index, Split(seed=1, train=0.8, val=0.1, test=0.1))
    b = split_index(index, Split(seed=2, train=0.8, val=0.1, test=0.1))
    assert a != b
    assert a == split_index(index, Split(seed=1, train=0.8, val=0.1, test=0.1))


def test_split_rejects_fractions_not_summing_to_one():
    index = [{"patient_id": p} for p in range(10)]
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_index(index, Split(seed=0, train=0.7, val=0.1, test=0.1))
