from dataclasses import replace

import numpy as np
import pytest

from src.evaluation.stress import spread_shock
from src.market.synth import MarketConfig, generate
from src.valuation.breaker import BreakerConfig, ShockBreaker, is_breach
from src.valuation.conformal import RollingConformal
from src.valuation.model import QuantileModel
from src.valuation.pipeline import Split, run

LO, HI = np.zeros(40), np.ones(40)


def outcomes(above=0, below=0):
    values = np.full(40, 0.5)
    values[:above] = 2.0
    values[above:above + below] = -1.0
    return values


@pytest.mark.parametrize("above,below,expected", [
    (4, 0, False),    # normal miss count
    (20, 0, True),    # jump up
    (0, 20, True),    # jump down
    (10, 10, False),  # noisier, no direction
])
def test_breach_needs_excess_and_direction(above, below, expected):
    assert is_breach(LO, HI, outcomes(above, below), 0.1) is expected


def test_thin_day_cannot_trip():
    assert not is_breach(LO[:5], HI[:5], np.full(5, 2.0), 0.1)


@pytest.mark.parametrize("jump", [0.02, -0.007])
def test_trip_measure_and_release(jump):
    guard = ShockBreaker(0.1, window=80, min_scores=100)
    normal = RollingConformal()
    quantiles = np.tile([0.019, 0.02, 0.021], (40, 1))
    spread = 0.02 + jump + np.linspace(-0.0005, 0.0005, 40)
    groups = np.zeros(40, dtype=int)
    lo, hi = quantiles[:, 0], quantiles[:, 2]
    assert guard.observe(0, groups, quantiles, lo, hi, spread, normal) is normal
    assert guard.tripped and guard.shift == pytest.approx(jump)
    assert guard.calibrator(normal) is normal  # not enough post-break scores yet

    # The model catches up with the new level, so the shift decays and it releases.
    caught_up = quantiles + jump
    for day in range(1, 12):
        quoted = guard.adjust(caught_up)
        current = guard.observe(day, groups, caught_up, quoted[:, 0] - 0.01,
                                quoted[:, 2] + 0.01, spread, normal)
        if not guard.tripped:
            break
    assert not guard.tripped and guard.shift == 0.0 and guard.trips == 1
    assert current is not normal  # pre-break scores dropped


@pytest.fixture(scope="module")
def shocked():
    market = generate(MarketConfig(n_issuers=30, n_bonds=150, n_days=160, seed=5))
    days = list(market.curve.date)
    split = Split(warmup=30, calibrate=90, test=120, eval_every=1)

    def go(data, breaker):
        return run(data, split, QuantileModel(max_iter=30, min_samples_leaf=20),
                   min_group=30, breaker=breaker)

    return market, days[135], go


def test_off_by_default(shocked):
    market, _, go = shocked
    assert "breaker" not in go(market, None).trades


def test_trips_only_after_the_shock_is_observed(shocked):
    market, day, go = shocked
    moved = spread_shock(market, day)
    plain, guarded = go(moved, None), go(moved, BreakerConfig())
    upto = guarded.trades.date <= day  # includes the shock day itself
    assert not guarded.trades.breaker[upto].any()
    for column in ("mid", "lo", "hi"):
        assert guarded.trades[column][upto].to_numpy() == pytest.approx(
            plain.trades[column][upto].to_numpy())
    on = guarded.grid[guarded.grid.breaker]
    assert len(on) and on.date.min() > day
    assert (on.flag == "refer to human").all()
    assert (on.lo <= on["mid"]).all() and (on["mid"] <= on.hi).all()


def test_same_day_outcomes_do_not_change_that_days_quote(shocked):
    market, day, go = shocked
    a = go(market, BreakerConfig()).trades
    changed = market.trades.copy()
    changed.loc[changed.date == day, "spread"] += 0.05
    b = go(replace(market, trades=changed), BreakerConfig()).trades
    for column in ("mid", "lo", "hi"):
        assert a[column][a.date <= day].to_numpy() == pytest.approx(
            b[column][b.date <= day].to_numpy())
