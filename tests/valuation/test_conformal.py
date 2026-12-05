import math

import numpy as np
import pandas as pd
import pytest

from src.valuation.conformal import (RollingConformal, conformal_quantile, interval, scores,
                           staleness_group)
from src.valuation.pipeline import flags


def test_finite_sample_quantile():
    values = np.arange(1.0, 20.0)  # n = 19, ceil(20 * 0.9) = 18
    assert conformal_quantile(values, 0.1) == 18.0
    assert conformal_quantile(values[:5], 0.1) == math.inf


def test_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    quantiles = np.tile([-0.01, 0.0, 0.01], (20000, 1))  # deliberately too narrow
    y = rng.normal(0, 0.02, 20000)
    offset = conformal_quantile(scores(quantiles[:10000], y[:10000]), 0.1)
    lo, hi = interval(quantiles[10000:], np.full(10000, offset))
    assert np.mean((y[10000:] >= lo) & (y[10000:] <= hi)) == pytest.approx(0.9, abs=0.015)


def test_median_stays_inside_when_shrinking():
    quantiles = np.array([[0.01, 0.02, 0.05]])
    lo, hi = interval(quantiles, np.array([-5.0]))
    assert lo[0] <= 0.02 <= hi[0]


def test_current_and_future_scores_are_ignored():
    c = RollingConformal(min_group=1)
    c.add(1, [0] * 20, [0.0] * 20)
    c.add(2, [0] * 20, [100.0] * 20)
    assert c.offsets(2, [0])[0] == 0.0


def test_no_history_gives_unbounded_interval():
    assert RollingConformal().offsets(5, [0])[0] == math.inf


def test_out_of_order_scores_rejected():
    c = RollingConformal()
    c.add(5, [0], [0.0])
    with pytest.raises(ValueError):
        c.add(4, [0], [0.0])


def test_alpha_adapts_in_the_right_direction():
    c = RollingConformal(alpha=0.1)
    c.adapt([True] * 10)
    assert c.alpha < 0.1  # misses: widen
    for _ in range(100):
        c.adapt([False] * 10)
    assert c.alpha > 0.1  # hits: tighten


def test_staleness_groups():
    assert list(staleness_group([1, 5, 6, 30, 31, np.nan])) == [0, 0, 1, 1, 2, 2]


def test_flags_follow_absolute_width():
    frame = pd.DataFrame({
        "lo": [0.002, 0.050, 0.050, 0.002],
        "mid": [0.004, 0.060, 0.060, 0.004],
        "hi": [0.006, 0.062, 0.090, 0.006],
        "effective_n": [10, 10, 10, 1],
    })
    assert list(flags(frame, (0.01, 0.03))) == [
        "reliable", "wide uncertainty", "refer to human", "refer to human"]
