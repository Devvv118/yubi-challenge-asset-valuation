import numpy as np
import pandas as pd
import pytest

from src.market.synth import (BASE_CURVE, RATING_BASE, MarketConfig, generate,
                       liquidity_premium, to_bond)
from src.pricing.pricer import implied_spread

CFG = MarketConfig(n_issuers=10, n_bonds=40, n_days=60, seed=7)


@pytest.fixture(scope="module")
def market():
    return generate(CFG)


def test_deterministic(market):
    again = generate(CFG)
    pd.testing.assert_frame_equal(market.trades, again.trades)
    pd.testing.assert_frame_equal(market.truth, again.truth)


def test_seed_changes_data(market):
    other = generate(MarketConfig(n_issuers=10, n_bonds=40, n_days=60, seed=8))
    assert not market.truth.true_spread.equals(other.truth.true_spread)


def test_truth_covers_every_bond_day(market):
    assert len(market.truth) == CFG.n_bonds * CFG.n_days
    assert not market.truth.duplicated(["date", "bond_id"]).any()


def test_true_spreads_positive_and_finite(market):
    assert np.isfinite(market.truth.true_spread).all()
    assert (market.truth.true_spread > 0).all()


def test_trades_do_not_leak_hidden_state(market):
    assert not {"true_spread", "liquidity"} & set(market.trades.columns)


def test_trade_prices_match_spreads(market):
    bonds = {r.bond_id: to_bond(r) for r in market.bonds.itertuples()}
    shifts = dict(zip(market.curve.date, market.curve.level_shift))
    for t in market.trades.head(100).itertuples():
        solved = implied_spread(bonds[t.bond_id], t.date,
                                BASE_CURVE.shifted(shifts[t.date]), t.clean_price)
        assert solved == pytest.approx(t.spread, abs=1e-9)


def test_trading_is_sparse(market):
    assert 0 < len(market.trades) < 0.5 * len(market.truth)


def test_economic_ordering():
    assert list(RATING_BASE) == sorted(RATING_BASE)
    assert liquidity_premium(0.1) > liquidity_premium(0.9)
