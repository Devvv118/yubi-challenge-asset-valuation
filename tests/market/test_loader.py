import pandas as pd
import pytest

from src.cli.value_data import main
from src.market.loader import DataError, load_market
from src.market.synth import BASE_CURVE, MarketConfig, generate


@pytest.fixture(scope="module")
def market():
    return generate(MarketConfig(n_issuers=15, n_bonds=60, n_days=160, seed=5))


def write(market, folder, trades=None, bonds=None, curve=None):
    folder.mkdir(parents=True, exist_ok=True)
    (market.bonds.drop(columns="liquidity") if bonds is None else bonds) \
        .to_csv(folder / "bonds.csv", index=False)
    (market.trades if trades is None else trades).to_csv(folder / "trades.csv", index=False)
    (market.curve if curve is None else curve).to_csv(folder / "curve.csv", index=False)
    return folder


def test_round_trip(market, tmp_path):
    loaded, curves = load_market(write(market, tmp_path))
    assert len(loaded.bonds) == len(market.bonds)
    assert list(loaded.curve.date) == list(market.curve.date)
    assert loaded.trades.spread.to_numpy() == pytest.approx(market.trades.spread.to_numpy())
    assert loaded.truth.empty and "liquidity" not in loaded.bonds
    assert len(curves) == len(market.curve)


def test_prices_and_explicit_curve_recover_spreads(market, tmp_path):
    curve = pd.DataFrame([
        {"date": d, "tenor": t, "zero": z + s}
        for d, s in zip(market.curve.date, market.curve.level_shift)
        for t, z in zip(BASE_CURVE.tenors, BASE_CURVE.zeros)])
    bonds = market.bonds.drop(columns=["liquidity", "rating_id", "sector_id"])
    trades = market.trades.drop(columns="spread")
    loaded, _ = load_market(write(market, tmp_path, trades, bonds, curve))
    assert loaded.trades.spread.to_numpy() == pytest.approx(
        market.trades.spread.to_numpy(), abs=1e-9)
    assert list(loaded.bonds.rating_id) == list(market.bonds.rating_id)


@pytest.mark.parametrize("column,value,message", [
    ("volume", -1.0, "volume"),
    ("spread", float("nan"), "spread"),
    ("bond_id", "UNKNOWN", "not in bonds"),
    ("date", "01/02/2025", "YYYY-MM-DD"),
    ("date", "2001-01-01", "no curve"),
])
def test_bad_trades_rejected(market, tmp_path, column, value, message):
    trades = market.trades.astype({"date": str})
    trades.loc[trades.index[0], column] = value
    with pytest.raises(DataError, match=message):
        load_market(write(market, tmp_path, trades=trades))


def test_unknown_rating_and_missing_file_rejected(market, tmp_path):
    bonds = market.bonds.drop(columns=["liquidity", "rating_id"]).assign(rating="ZZ")
    with pytest.raises(DataError, match="unknown ratings"):
        load_market(write(market, tmp_path, bonds=bonds))
    with pytest.raises(DataError, match="missing file"):
        load_market(tmp_path / "nowhere")


def test_command_values_every_live_bond(tmp_path):
    market = generate(MarketConfig(n_issuers=20, n_bonds=80, n_days=250, seed=5))
    data = write(market, tmp_path / "data")
    main(["--data", str(data), "--out", str(tmp_path / "out")])
    out = pd.read_csv(tmp_path / "out" / "valuations.csv")
    last = market.curve.date.iloc[-1]
    live = market.bonds[(market.bonds.issue <= last) & (market.bonds.maturity > last)]
    assert sorted(out.bond_id) == sorted(live.bond_id)
    assert set(out.date) == {str(last)}
    priced = out.dropna(subset=["clean_price"])
    assert (priced.price_lo <= priced.clean_price).all()
    assert (priced.clean_price <= priced.price_hi).all()


def test_too_little_data_fails_cleanly(market, tmp_path):
    data = write(market, tmp_path, trades=market.trades.head(50))
    with pytest.raises(SystemExit, match="too few trades"):
        main(["--data", str(data), "--out", str(tmp_path / "out")])
