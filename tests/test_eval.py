import numpy as np
import pytest
import torch

from ekgclf.data.splitter import SplitIndices
from ekgclf.eval import calibrate_and_threshold, per_label_f1_thresholds, require_nonempty_splits


def _logit(p):
    return torch.logit(torch.tensor(p, dtype=torch.float32))


def _separable_val_and_test():
    """Validation separates at 0.35 (negatives <= 0.3, positives >= 0.8).

    Test prob 0.4 is positive under the fitted 0.35 but negative under a constant 0.5.
    """
    logits_val = _logit([[0.9], [0.2], [0.8], [0.3]])
    y_val = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    logits_test = _logit([[0.4], [0.1]])
    return logits_val, y_val, logits_test


def test_label_without_validation_positives_keeps_default_threshold():
    y_val = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    probs_val = np.array([[0.9, 0.6], [0.2, 0.2], [0.8, 0.1], [0.3, 0.3]])
    thr = per_label_f1_thresholds(y_val, probs_val)
    assert thr[1] == 0.5
    # label 0: positives at 0.8/0.9, negatives at <=0.3; smallest F1-optimal grid value above 0.3
    assert np.isclose(thr[0], 0.35)


@pytest.mark.parametrize(
    "splits, name",
    [
        (SplitIndices(train=[0, 1, 2, 3], val=[], test=[4]), "val"),
        (SplitIndices(train=[0, 1, 2, 3], val=[4], test=[]), "test"),
    ],
)
def test_empty_split_raises_naming_the_split(splits, name):
    with pytest.raises(ValueError, match=rf"{name} split is empty.*too few patients"):
        require_nonempty_splits(splits)


def test_nonempty_splits_pass():
    require_nonempty_splits(SplitIndices(train=[0], val=[1], test=[2]))


def test_thresholds_fitted_on_validation_decide_test_predictions():
    logits_val, y_val, logits_test = _separable_val_and_test()

    probs, y_pred = calibrate_and_threshold(
        logits_val, y_val, logits_test, calibration_method="none", threshold_mode="optimal"
    )

    np.testing.assert_allclose(probs, [[0.4], [0.1]], atol=1e-6)
    assert y_pred.tolist() == [[1], [0]]


@pytest.mark.parametrize(
    "mode, fixed_values, expected",
    [("fixed", [0.3], [[1], [0]]), ("default", None, [[0], [0]])],
)
def test_fixed_and_default_threshold_modes_ignore_validation(mode, fixed_values, expected):
    logits_val, y_val, logits_test = _separable_val_and_test()

    _, y_pred = calibrate_and_threshold(
        logits_val, y_val, logits_test,
        calibration_method="none", threshold_mode=mode, fixed_values=fixed_values,
    )

    assert y_pred.tolist() == expected


def test_temperature_fitted_on_validation_changes_test_probabilities():
    # Overconfident validation logits: +-4 with labels right only half the time -> T > 1
    logits_val = torch.tensor([[4.0], [4.0], [-4.0], [-4.0]])
    y_val = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    logits_test = _logit([[0.9]])

    probs, _ = calibrate_and_threshold(
        logits_val, y_val, logits_test, calibration_method="temperature", threshold_mode="fixed"
    )

    assert 0.5 < probs[0, 0] < 0.85


def test_fixed_mode_with_empty_fixed_values_raises():
    logits_val, y_val, logits_test = _separable_val_and_test()

    with pytest.raises(ValueError, match="fixed_values"):
        calibrate_and_threshold(
            logits_val, y_val, logits_test,
            calibration_method="none", threshold_mode="fixed", fixed_values=[],
        )
