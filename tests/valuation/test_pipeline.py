import numpy as np
import pytest

from src.valuation.features import FeatureBuilder
from src.valuation.model import QuantileModel
from src.valuation.pipeline import Split, run
from src.market.synth import MarketConfig, generate


@pytest.fixture(scope="module")
def market():
    return generate(MarketConfig(n_issuers=15, n_bonds=60, n_days=160, seed=5))


@pytest.fixture(scope="module")
def result(market):
    return run(market, Split(warmup=30, calibrate=90, test=120, eval_every=10),
               QuantileModel(max_iter=30, min_samples_leaf=20), min_group=30)


def test_features_have_no_lookahead(market):
    bonds = market.bonds.drop(columns="liquidity")
    cut = market.curve.date.iloc[100]
    full = FeatureBuilder(bonds, market.trades)
    past = FeatureBuilder(bonds, market.trades[market.trades.date < cut])
    for bond_id in bonds.bond_id:
        a, b = full.row(bond_id, cut), past.row(bond_id, cut)
        assert (a is None) == (b is None)
        if a:
            for key, value in a.items():
                if isinstance(value, float):
                    assert np.isclose(value, b[key], equal_nan=True), key
                else:
                    assert value == b[key], key


def test_intervals_contain_the_point_estimate(result):
    for frame in (result.trades, result.grid):
        assert (frame.lo <= frame["mid"]).all()
        assert (frame["mid"] <= frame.hi).all()


def test_every_valuation_has_a_flag(result):
    assert set(result.grid.flag) <= {"reliable", "wide uncertainty", "refer to human"}


def test_conformal_coverage_is_sane(result):
    covered = result.trades.spread.between(result.trades.lo, result.trades.hi).mean()
    assert 0.80 <= covered <= 0.98


def test_hidden_state_never_reaches_the_model(result):
    for frame in (result.trades, result.grid):
        assert not {"true_spread", "liquidity"} & set(frame.columns)


def test_bad_split_rejected(market):
    with pytest.raises(ValueError):
        run(market, Split(warmup=30, calibrate=20, test=120))
