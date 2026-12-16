import warnings

import numpy as np
from sklearn.metrics import f1_score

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


def test_f1_scores_an_all_positive_label_predicted_all_positive_as_one():
    y = np.ones((4, 1), dtype=int)
    f1 = f1_per_label(y, y)
    assert f1["per_label"][0] == 1.0 and f1["macro"] == 1.0


def test_f1_counts_false_positives_on_an_all_negative_label_in_the_macro():
    y = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    yhat = np.array([[1, 1], [0, 0], [1, 1], [0, 0]])  # label 0 perfect, label 1 two FPs
    f1 = f1_per_label(y, yhat)
    assert f1["per_label"].tolist() == [1.0, 0.0]
    assert f1["macro"] == 0.5


def test_f1_scores_an_all_negative_label_predicted_all_negative_as_zero():
    # Undefined (0/0); scored 0.0 like eval.py's zero_division=0, and counted.
    y = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    f1 = f1_per_label(y, y)
    assert f1["per_label"].tolist() == [1.0, 0.0]
    assert f1["macro"] == 0.5


def test_f1_macro_matches_sklearn_macro_with_zero_division_zero():
    # Parity with sklearn's macro F1, zero_division=0.
    y = np.array([[1, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 0, 1, 1]])
    yhat = np.array([[1, 1, 1, 0], [1, 0, 1, 0], [0, 0, 1, 1], [0, 0, 1, 1]])
    expected = f1_score(y, yhat, average="macro", zero_division=0)
    assert np.isclose(f1_per_label(y, yhat)["macro"], expected)


def test_f1_scores_a_single_all_negative_label_as_zero_not_as_two_classes():
    # An (n, 1) array must be one label, not sklearn's two-class (0 vs 1) data.
    y = np.zeros((4, 1), dtype=int)
    assert f1_per_label(y, y)["per_label"].tolist() == [0.0]
    assert f1_per_label(y, y)["macro"] == 0.0
    fp = np.array([[1], [0], [0], [0]])
    assert f1_per_label(y, fp)["per_label"].tolist() == [0.0]
    assert f1_per_label(y, fp)["macro"] == 0.0


def test_f1_scores_a_single_mixed_label_by_its_positive_class():
    y = np.array([[1], [1], [0], [0]])
    yhat = np.array([[1], [0], [0], [0]])
    assert np.isclose(f1_per_label(y, yhat)["macro"], 2 / 3)
