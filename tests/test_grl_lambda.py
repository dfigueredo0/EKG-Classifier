import math
from itertools import pairwise

from ekgclf.train_dann import grl_lambda


def test_zero_at_start():
    assert grl_lambda(0, 20) == 0


def test_monotonic_and_approaches_max():
    vals = [grl_lambda(e, 50, 10, 0.8) for e in range(51)]
    assert all(b >= a for a, b in pairwise(vals))
    assert vals[-1] <= 0.8
    assert abs(vals[-1] - 0.8) < 1e-3


def test_defaults_match_old_formula():
    for e in range(11):
        old = 2.0 / (1.0 + math.exp(-10 * e / 10)) - 1.0
        assert math.isclose(grl_lambda(e, 10), old, rel_tol=1e-9, abs_tol=1e-12)
