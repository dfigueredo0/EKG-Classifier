import warnings

import numpy as np

from ekgclf.metrics import auroc_per_label, expected_calibration_error, f1_per_label


def test_ece_basic():
    y = np.array([[1,0],[0,1],[1,0],[0,1]])
    p = np.array([[0.9,0.1],[0.1,0.9],[0.8,0.2],[0.2,0.8]])
    ece = expected_calibration_error(y,p,n_bins=10)
    assert np.isclose(ece, 0.15, atol=1e-6)

def test_auroc_f1_shapes():
    y = np.array([[1,0,1],[0,1,0]])
    p = np.array([[0.9,0.2,0.8],[0.1,0.7,0.3]])
    au = auroc_per_label(y,p)
    f1 = f1_per_label(y,(p>=0.5).astype(int))
    assert "macro" in au and "macro" in f1 and "micro" in f1


def test_ece_includes_zero_probability():
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])
    y_true = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y_true, y_prob) == 0.0


def test_auroc_is_nan_not_an_error_when_targets_are_single_class():
    y = np.ones((4, 1), dtype=int)
    p = np.array([[0.9], [0.2], [0.7], [0.4]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # sklearn < 1.6 raises here instead of warning
        au = auroc_per_label(y, p)
    assert np.isnan(au["macro"]) and np.isnan(au["micro"])
