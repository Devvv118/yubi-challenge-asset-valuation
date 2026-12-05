import pytest

from src.evaluation.stress import spread_shock, thin_liquidity, unseen_issuers
from src.market.synth import MarketConfig, generate


@pytest.fixture(scope="module")
def market():
    return generate(MarketConfig(n_issuers=10, n_bonds=30, n_days=60, seed=2))


def test_shock_only_affects_later_days_and_copies(market):
    day = market.curve.date.iloc[30]
    original = market.trades.spread.copy()
    shocked = spread_shock(market, day, 0.02)
    moved = shocked.trades.spread - original
    assert moved[market.trades.date < day].abs().max() == 0
    assert moved[market.trades.date >= day].to_numpy() == pytest.approx(0.02)
    assert market.trades.spread.equals(original)


def test_thinning_keeps_all_history(market):
    day = market.curve.date.iloc[30]
    thin = thin_liquidity(market, day)
    assert (thin.trades.date < day).sum() == (market.trades.date < day).sum()
    assert len(thin.trades) < len(market.trades)


def test_unseen_issuers_have_no_history(market):
    day = market.curve.date.iloc[30]
    cold, ids = unseen_issuers(market, day)
    assert ids
    assert not (cold.trades.bond_id.isin(ids) & (cold.trades.date < day)).any()
