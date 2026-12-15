import torch
from torch.utils.data import Dataset

from ekgclf.training_utils import make_fast_loaders


class _Tiny(Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, i):
        return torch.zeros(12, 16), torch.zeros(3)


def test_make_fast_loaders_num_workers_zero_iterates():
    dl_train, dl_val = make_fast_loaders(_Tiny(), _Tiny(), 2, 2, pin=False, num_workers=0)
    assert sum(x.shape[0] for x, _ in dl_train) == 5
    assert sum(x.shape[0] for x, _ in dl_val) == 5
