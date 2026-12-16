import json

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


def _overconfident_val():
    """Logits +-4 (prob 0.98/0.02) whose sign is right for 4 of 5 records each.

    Best temperature is finite, 4 / ln 4 ~ 2.89: it maps +-4 to probabilities 0.8 / 0.2.
    """
    logits_val = torch.tensor([[4.0]] * 5 + [[-4.0]] * 5)
    y_val = torch.tensor([[1.0]] * 4 + [[0.0]] + [[0.0]] * 4 + [[1.0]])
    return logits_val, y_val


def test_temperature_fitted_on_validation_changes_test_probabilities():
    logits_val, y_val = _overconfident_val()
    logits_test = torch.tensor([[4.0]])

    probs, _ = calibrate_and_threshold(
        logits_val, y_val, logits_test, calibration_method="temperature", threshold_mode="fixed"
    )

    # Unscaled this would be sigmoid(4) ~ 0.98; calibrated it matches the validation accuracy
    np.testing.assert_allclose(probs, [[0.8]], atol=0.01)


def test_thresholds_are_fitted_on_temperature_calibrated_validation_probabilities():
    # Calibrated validation (0.8 / 0.2) fits a threshold of 0.2-0.25; raw (0.98 / 0.02) fits 0.05.
    logits_val, y_val = _overconfident_val()
    logits_test = torch.tensor([[-6.0]])  # calibrated ~0.11: between the two thresholds

    probs, y_pred = calibrate_and_threshold(
        logits_val, y_val, logits_test, calibration_method="temperature", threshold_mode="optimal"
    )

    assert 0.05 < probs[0, 0] < 0.2
    assert y_pred.tolist() == [[0]]


def test_fixed_mode_with_empty_fixed_values_raises():
    logits_val, y_val, logits_test = _separable_val_and_test()

    with pytest.raises(ValueError, match="fixed_values"):
        calibrate_and_threshold(
            logits_val, y_val, logits_test,
            calibration_method="none", threshold_mode="fixed", fixed_values=[],
        )


def test_eval_config_has_no_calibration_switch_besides_method():
    """eval reads only method and ece_bins; 'method: none' is the off switch."""
    from pathlib import Path

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "eval.yaml")
    assert set(cfg.eval.calibration) == {"method", "ece_bins"}


def test_eval_metrics_are_json_and_share_macro_f1_with_eval_dann():
    from ekgclf.eval import summary_metrics
    from ekgclf.metrics import f1_per_label

    y_true = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 1], [0, 0, 0]], dtype=float)
    probs = np.array([[0.9, 0.6, 0.2], [0.2, 0.1, 0.7], [0.8, 0.1, 0.4], [0.3, 0.2, 0.1]])
    y_pred = (probs >= 0.5).astype(int)

    out = json.loads(json.dumps(summary_metrics(y_true, probs, y_pred, ece=0.1)))

    assert out["macro_f1"] == f1_per_label(y_true, y_pred)["macro"]
    assert isinstance(out["macro_auroc"], float)
