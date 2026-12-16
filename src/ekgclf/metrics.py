from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def auroc_per_label(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # assume shape (n_samples, n_labels)
    n_labels = y_true.shape[1]
    per_label = []

    for i in range(n_labels):
        y_i = y_true[:, i]
        p_i = y_prob[:, i]

        # skip labels with only one class present
        if y_i.max() == y_i.min():
            per_label.append(np.nan)
        else:
            per_label.append(roc_auc_score(y_i, p_i))

    per_label = np.array(per_label, dtype=float)

    macro = np.nanmean(per_label) if not np.isnan(per_label).all() else np.nan
    flat = y_true.ravel()
    micro = roc_auc_score(flat, y_prob.ravel()) if flat.max() != flat.min() else np.nan

    return {
        "per_label": per_label,
        "macro": float(macro),
        "micro": float(micro),
    }

def f1_per_label(y_true, y_pred):
    """Per-label, macro and micro F1 over every label.

    A label with no positives in either truth or prediction scores 0.0
    (``zero_division=0``). With two or more labels the macro average matches sklearn's
    ``f1_score(..., average="macro", zero_division=0)``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # One column at a time: sklearn reads an (n, 1) array as two-class data.
    per_label = np.array(
        [f1_score(y_true[:, i], y_pred[:, i], zero_division=0) for i in range(y_true.shape[1])],
        dtype=float,
    )

    return {
        "per_label": per_label,
        "macro": float(per_label.mean()),
        "micro": float(f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
    }

def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-width bins [0,1]."""
    confidences = y_prob.ravel()
    labels = y_true.ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo if i == 0 else confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        acc = labels[mask].mean()
        conf = confidences[mask].mean()
        ece += (mask.mean()) * abs(acc - conf)
    return float(ece)
