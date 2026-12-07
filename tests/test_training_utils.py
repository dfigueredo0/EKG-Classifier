import torch
from omegaconf import OmegaConf
from torch.utils.data import TensorDataset

from ekgclf.training_utils import config_num_workers, make_fast_loaders, select_device


def _tiny_dataset(n: int) -> TensorDataset:
    return TensorDataset(torch.randn(n, 12, 64), torch.randint(0, 2, (n, 5)).float())


def test_make_fast_loaders_without_workers_iterates():
    ds_train, ds_val = _tiny_dataset(10), _tiny_dataset(6)
    dl_train, dl_val = make_fast_loaders(ds_train, ds_val, train_bs=4, eval_bs=3, num_workers=0, pin=False)

    assert dl_train.num_workers == 0 and dl_val.num_workers == 0
    assert sum(x.shape[0] for x, _ in dl_train) == 10
    batches = list(dl_val)
    assert [x.shape for x, _ in batches] == [torch.Size([3, 12, 64])] * 2
    assert torch.equal(torch.cat([x for x, _ in batches]), ds_val.tensors[0])


def test_make_fast_loaders_with_workers_keeps_them_alive():
    dl_train, dl_val = make_fast_loaders(_tiny_dataset(4), _tiny_dataset(4), 2, 2, num_workers=1, pin=False)
    assert dl_train.num_workers == 1 and dl_train.persistent_workers
    assert dl_val.prefetch_factor == 4


def test_config_num_workers_prefers_data_then_io_then_default():
    assert config_num_workers(OmegaConf.create({"data": {"num_workers": 0}, "io": {"num_workers": 3}}), 8) == 0
    assert config_num_workers(OmegaConf.create({"io": {"num_workers": 3}}), 8) == 3
    assert config_num_workers(OmegaConf.create({}), 8) == 8


def test_select_device_honours_explicit_choice():
    assert select_device("cpu") == torch.device("cpu")
    assert select_device("auto").type in {"cpu", "cuda"}
