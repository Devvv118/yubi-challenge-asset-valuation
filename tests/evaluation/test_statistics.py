import numpy as np
import pytest

from src.evaluation.statistics import block_bootstrap, mean_interval


def test_mean_interval_matches_student_t():
    mean, low, high = mean_interval([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert high - mean == pytest.approx(4.302653 / np.sqrt(3), rel=1e-6)
    assert mean - low == pytest.approx(high - mean)


def test_mean_interval_needs_two_values():
    with pytest.raises(ValueError):
        mean_interval([1.0])


def test_bootstrap_is_exact_for_constant_values():
    assert block_bootstrap(np.full(40, 5.0), np.repeat(np.arange(10), 4), block=2) == (5, 5, 5)


def test_bootstrap_interval_covers_the_estimate_and_is_seeded():
    rng = np.random.default_rng(1)
    values, days = rng.normal(size=500), np.repeat(np.arange(50), 10)
    mean, low, high = block_bootstrap(values, days, block=5)
    assert low < mean < high
    assert block_bootstrap(values, days, block=5) == (mean, low, high)


def test_bootstrap_rejects_oversized_block():
    with pytest.raises(ValueError):
        block_bootstrap([1.0, 2.0], [0, 1], block=3)
