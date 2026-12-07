import numpy as np
import pytest

from ekgclf.run_dann_demo import load_external_signal


def test_npy_resampled_and_zscored(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(2500) / 250.0
    sig = np.stack([np.sin(2 * np.pi * (1 + i / 12) * t) * (i + 1) + 5 for i in range(12)], 1)
    sig += 0.01 * rng.standard_normal(sig.shape)
    p = tmp_path / "x.npy"
    np.save(p, sig)
    x = load_external_signal(p, fs=250)
    assert x.shape == (1, 12, 5000)
    assert np.allclose(x[0].mean(dim=1).numpy(), 0, atol=1e-4)
    assert np.allclose(x[0].std(dim=1).numpy(), 1, atol=1e-3)


def test_wrong_lead_count_raises(tmp_path):
    p = tmp_path / "x.npy"
    np.save(p, np.zeros((1000, 3)))
    with pytest.raises(ValueError, match="12"):
        load_external_signal(p)


def test_not_2d_raises(tmp_path):
    p = tmp_path / "x.npy"
    np.save(p, np.zeros(1000))
    with pytest.raises(ValueError):
        load_external_signal(p)
