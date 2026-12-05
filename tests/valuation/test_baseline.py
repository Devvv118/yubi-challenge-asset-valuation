from datetime import date, timedelta

import pandas as pd
import pytest

from src.valuation.baseline import ComparableBaseline
from src.market.synth import MarketConfig, generate

D0 = date(2025, 1, 6)


def bonds():
    return pd.DataFrame({
        "bond_id": ["B0", "B1", "B2"],
        "issuer_id": [0, 1, 2],
        "sector_id": [0, 0, 1],
        "rating_id": [2, 2, 5],
        "maturity": [date(2030, 1, 1)] * 3,
    })


def trades(*rows):
    return pd.DataFrame(
        [{"date": D0 + timedelta(days=d), "bond_id": b, "spread": s, "volume": 5e6}
         for d, b, s in rows])


def after(days):
    return D0 + timedelta(days=days)


def test_single_own_trade_is_returned():
    est = ComparableBaseline(bonds(), trades((0, "B0", 0.02))).value("B0", after(1))
    assert est.spread == pytest.approx(0.02)
    assert est.days_since_own_trade == 1
    assert est.n_comps == 1


def test_same_day_trade_is_not_used():
    assert ComparableBaseline(bonds(), trades((0, "B0", 0.02))).value("B0", D0) is None


def test_distant_rating_is_not_comparable():
    assert ComparableBaseline(bonds(), trades((0, "B2", 0.05))).value("B0", after(1)) is None


def test_own_trade_outweighs_peer():
    model = ComparableBaseline(bonds(), trades((0, "B0", 0.025), (0, "B1", 0.015)))
    assert 0.0225 < model.value("B0", after(1)).spread < 0.025


def test_stale_trade_moves_with_the_market():
    model = ComparableBaseline(
        bonds(), trades((0, "B0", 0.02), (0, "B1", 0.02), (45, "B1", 0.03)))
    assert model.value("B0", after(46)).spread == pytest.approx(0.03)


def test_matured_bond_has_no_estimate():
    model = ComparableBaseline(bonds(), trades((0, "B0", 0.02)))
    assert model.value("B0", date(2030, 1, 1)) is None


def test_unknown_bond_raises():
    with pytest.raises(KeyError):
        ComparableBaseline(bonds(), trades((0, "B0", 0.02))).value("NOPE", after(1))


@pytest.fixture(scope="module")
def market():
    return generate(MarketConfig(n_issuers=10, n_bonds=40, n_days=90, seed=3))


def test_no_lookahead(market):
    """Changing the present and future must not change a past valuation."""
    observable = market.bonds.drop(columns="liquidity")
    cut = market.curve.date.iloc[60]
    tampered = market.trades.copy()
    tampered.loc[tampered.date >= cut, "spread"] *= 10
    full = ComparableBaseline(observable, tampered)
    past = ComparableBaseline(observable, market.trades[market.trades.date < cut])
    for bond_id in observable.bond_id:
        assert full.value(bond_id, cut) == past.value(bond_id, cut)


def test_input_order_does_not_matter(market):
    observable = market.bonds.drop(columns="liquidity")
    shuffled = market.trades.sample(frac=1.0, random_state=1)
    day = market.curve.date.iloc[-1]
    a = ComparableBaseline(observable, market.trades)
    b = ComparableBaseline(observable, shuffled)
    for bond_id in observable.bond_id:
        assert a.value(bond_id, day).spread == pytest.approx(b.value(bond_id, day).spread)


def test_estimate_invariants(market):
    model = ComparableBaseline(market.bonds.drop(columns="liquidity"), market.trades)
    day = market.curve.date.iloc[-1]
    for bond_id in market.bonds.bond_id:
        est = model.value(bond_id, day)
        assert est.spread > 0
        assert 1.0 - 1e-9 <= est.effective_n <= est.n_comps + 1e-9
        assert est.dispersion >= 0
        assert all(traded < day for _, traded, _, _ in est.top_comps)
