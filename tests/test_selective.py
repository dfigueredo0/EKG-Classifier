import pytest
import torch
from sklearn.metrics import f1_score

from ekgclf.models.selective import confidence_gating, risk_coverage


def test_gating_accepts_by_max_probability_with_boundary_included():
    probs = torch.tensor([
        [0.9, 0.1],   # max 0.9 -> accept
        [0.5, 0.2],   # max exactly 0.5 -> accept
        [0.4, 0.3],   # max 0.4 -> reject
        [0.1, 0.6],   # max from second column -> accept
    ])
    mask = confidence_gating(probs, threshold=0.5)
    assert mask.tolist() == [True, True, False, True]


def test_gating_threshold_is_respected():
    probs = torch.tensor([[0.9, 0.1], [0.7, 0.2]])
    assert confidence_gating(probs, threshold=0.8).tolist() == [True, False]


# Confidences: 0.9, 0.6, 0.8, 0.7 -> order by confidence: idx 0, 2, 3, 1
SCORES = torch.tensor([
    [0.9, 0.1],
    [0.6, 0.2],
    [0.2, 0.8],
    [0.7, 0.3],
])
LABELS = torch.tensor([
    [1, 0],
    [0, 1],  # wrong prediction (least confident sample)
    [0, 1],
    [1, 0],
])


def test_one_risk_per_coverage():
    risks = risk_coverage(SCORES, LABELS, [0.25, 0.5, 1.0])
    assert len(risks) == 3


def test_full_coverage_is_one_minus_macro_f1_of_whole_batch():
    expected = 1 - f1_score(
        LABELS.numpy(), (SCORES.numpy() >= 0.5).astype(int),
        average="macro", zero_division=0,
    )
    (risk,) = risk_coverage(SCORES, LABELS, [1.0])
    assert risk == pytest.approx(expected)
    assert 0 < risk < 1


def test_coverage_keeps_most_confident_samples_first():
    # Top 3 by confidence are idx 0, 2, 3, all predicted correctly -> risk 0.
    # Full coverage adds the wrong sample 1 -> risk > 0.
    r75, r100 = risk_coverage(SCORES, LABELS, [0.75, 1.0])
    assert r75 == pytest.approx(0.0)
    assert r100 > 0


def test_tiny_coverage_still_keeps_one_sample():
    # Only the most confident sample (idx 0) is kept: risk equals that sample's
    # 1 - macro F1, not an empty-selection value.
    expected = 1 - f1_score(
        LABELS[:1].numpy(), (SCORES[:1].numpy() >= 0.5).astype(int),
        average="macro", zero_division=0,
    )
    for cov in (0.01, 0.0):
        (risk,) = risk_coverage(SCORES, LABELS, [cov])
        assert risk == pytest.approx(expected)
