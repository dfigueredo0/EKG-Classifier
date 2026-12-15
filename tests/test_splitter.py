from ekgclf.data.splitter import patient_level_split

def test_patient_level_split_determinism():
    pids = [1,2,3,4,5,6,7,8,9,10]
    a = patient_level_split(pids, 0.8, 0.1, 0.1, seed=123)
    b = patient_level_split(pids, 0.8, 0.1, 0.1, seed=123)
    assert a.train == b.train and a.val == b.val and a.test == b.test


def _multi_source_index():
    # Same raw patient ids in both sources: they are different patients.
    idx = []
    for src in ("ptbxl", "mitbih"):
        for pid in range(100):
            for rec in range(2):
                idx.append({"source": src, "patient_id": pid, "record": rec})
    return idx


def test_split_index_keys_on_source_and_patient_and_follows_config():
    from ekgclf.data.splitter import split_index
    from ekgclf.settings import Split

    index = _multi_source_index()
    cfg = Split(seed=7, train=0.8, val=0.1, test=0.1)
    sp = split_index(index, cfg)

    def patients(ids):
        return {(index[i]["source"], index[i]["patient_id"]) for i in ids}

    assert not patients(sp.train) & patients(sp.test)
    assert not patients(sp.train) & patients(sp.val)
    assert not patients(sp.val) & patients(sp.test)
    assert len(sp.train) + len(sp.val) + len(sp.test) == len(index)
    # 200 distinct (source, patient) pairs -> 160/20/20 patients, 2 records each
    assert len(sp.test) == 40 and len(sp.val) == 40
    # deterministic, and the seed comes from the config
    assert split_index(index, cfg).test == sp.test
    assert split_index(index, Split(seed=8)).test != sp.test


def test_split_index_rejects_fractions_not_summing_to_one():
    import pytest
    from ekgclf.data.splitter import split_index

    class Bad:
        seed, train, val, test = 1, 0.8, 0.2, 0.2

    with pytest.raises(ValueError):
        split_index(_multi_source_index(), Bad())


def test_eval_split_equals_train_split_and_test_patients_unseen(tmp_path):
    import json
    from ekgclf.data.splitter import load_index, split_index
    from ekgclf.settings import Split

    full = _multi_source_index()
    for src, name in (("ptbxl", "ptbxl_index.json"), ("mitbih", "mitbih_index.json")):
        recs = [{k: v for k, v in m.items() if k != "source"} for m in full if m["source"] == src]
        (tmp_path / name).write_text(json.dumps(recs))

    cfg = Split()
    train_side = split_index(load_index(tmp_path), cfg)  # what train.py / train_dann.py do
    eval_side = split_index(load_index(tmp_path), cfg)   # what eval.py / explain.py do
    assert (train_side.train, train_side.val, train_side.test) == (eval_side.train, eval_side.val, eval_side.test)

    index = load_index(tmp_path)
    key = lambda i: (index[i]["source"], index[i]["patient_id"])  # noqa: E731
    assert not {key(i) for i in train_side.train} & {key(i) for i in eval_side.test}
