import torch
from torch.utils.data import TensorDataset

from ekgclf.training_utils import make_fast_loaders


def test_make_fast_loaders_without_workers_iterates_dataset():
    ds_train = TensorDataset(torch.randn(10, 12, 50), torch.zeros(10, 3))
    ds_val = TensorDataset(torch.randn(4, 12, 50), torch.zeros(4, 3))

    dl_train, dl_val = make_fast_loaders(
        ds_train, ds_val, train_bs=4, eval_bs=2, pin=False, num_workers=0
    )

    assert sum(xb.shape[0] for xb, _ in dl_train) == 10
    assert [xb.shape[0] for xb, _ in dl_val] == [2, 2]
