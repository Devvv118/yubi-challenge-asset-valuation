"""Load user-supplied bonds, trades and curve CSV files, with validation.

bonds.csv   bond_id, issuer_id, sector or sector_id, rating or rating_id,
            issue, maturity, coupon, frequency, day_count
trades.csv  date, bond_id, volume, and spread or clean_price
curve.csv   date, tenor, zero   (or date, level_shift on the built-in curve)

Rates, spreads and coupons are decimals. Dates are YYYY-MM-DD. The curve dates
define the trading calendar; the last one is the valuation date.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.market.synth import BASE_CURVE, RATINGS, Market, to_bond
from src.pricing.curve import ZeroCurve
from src.pricing.pricer import implied_spread


class DataError(ValueError):
    """The supplied files cannot be used."""


def _read(folder: Path, name: str, required) -> pd.DataFrame:
    path = folder / name
    if not path.is_file():
        raise DataError(f"missing file: {path}")
    frame = pd.read_csv(path, dtype={"bond_id": str})
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise DataError(f"{name}: missing columns {missing}")
    if frame.empty:
        raise DataError(f"{name}: no rows")
    return frame


def _need_values(frame: pd.DataFrame, name: str, columns) -> None:
    empty = [c for c in columns if frame[c].isna().any()]
    if empty:
        raise DataError(f"{name}: empty values in {empty}")


def _dates(frame: pd.DataFrame, name: str, column: str) -> list[date]:
    parsed = pd.to_datetime(frame[column], format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():
        raise DataError(f"{name}: {column} must be YYYY-MM-DD")
    return [d.date() for d in parsed]


def _numbers(frame: pd.DataFrame, name: str, column: str) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DataError(f"{name}: {column} must be finite numbers")
    return values


def _load_bonds(folder: Path) -> pd.DataFrame:
    name = "bonds.csv"
    required = ["bond_id", "issuer_id", "issue", "maturity", "coupon",
                "frequency", "day_count"]
    bonds = _read(folder, name, required)
    _need_values(bonds, name, required)
    if bonds.bond_id.duplicated().any():
        raise DataError(f"{name}: duplicate bond_id")

    if "rating_id" in bonds:
        rating = _numbers(bonds, name, "rating_id")
        if not np.isin(rating, range(len(RATINGS))).all():
            raise DataError(f"{name}: rating_id must be 0..{len(RATINGS) - 1}")
    elif "rating" in bonds:
        unknown = sorted(set(bonds.rating.astype(str)) - set(RATINGS))
        if unknown:
            raise DataError(f"{name}: unknown ratings {unknown}; use {list(RATINGS)}")
        rating = np.array([RATINGS.index(r) for r in bonds.rating])
    else:
        raise DataError(f"{name}: needs rating or rating_id")
    bonds["rating_id"] = rating.astype(int)
    bonds["rating"] = [RATINGS[i] for i in bonds.rating_id]

    sector = "sector_id" if "sector_id" in bonds else "sector"
    if sector not in bonds:
        raise DataError(f"{name}: needs sector or sector_id")
    _need_values(bonds, name, [sector])
    if sector == "sector":
        bonds["sector_id"] = pd.factorize(bonds.sector.astype(str), sort=True)[0]
    bonds["issuer_id"] = pd.factorize(bonds.issuer_id.astype(str), sort=True)[0]

    bonds["issue"] = _dates(bonds, name, "issue")
    bonds["maturity"] = _dates(bonds, name, "maturity")
    bonds["coupon"] = _numbers(bonds, name, "coupon")
    bonds["frequency"] = _numbers(bonds, name, "frequency").astype(int)
    for row in bonds.itertuples():
        try:
            to_bond(row).periods  # validates day count, frequency and dates
        except ValueError as error:
            raise DataError(f"{name}: {row.bond_id}: {error}") from error
    return bonds


def _load_curves(folder: Path) -> dict[date, ZeroCurve]:
    name = "curve.csv"
    frame = _read(folder, name, ["date"])
    frame["date"] = _dates(frame, name, "date")
    if {"tenor", "zero"} <= set(frame.columns):
        frame["tenor"] = _numbers(frame, name, "tenor")
        frame["zero"] = _numbers(frame, name, "zero")
        curves = {}
        for day, group in frame.groupby("date"):
            group = group.sort_values("tenor")
            try:
                curves[day] = ZeroCurve(tuple(group.tenor), tuple(group.zero))
            except ValueError as error:
                raise DataError(f"{name}: {day}: {error}") from error
        return curves
    if "level_shift" in frame:
        if frame.date.duplicated().any():
            raise DataError(f"{name}: duplicate date")
        shifts = _numbers(frame, name, "level_shift")
        return {d: BASE_CURVE.shifted(float(s))
                for d, s in sorted(zip(frame.date, shifts))}
    raise DataError(f"{name}: needs tenor and zero, or level_shift")


def _load_trades(folder: Path, bonds: pd.DataFrame, curves) -> pd.DataFrame:
    name = "trades.csv"
    trades = _read(folder, name, ["date", "bond_id", "volume"])
    price_column = "spread" if "spread" in trades else "clean_price"
    if price_column not in trades:
        raise DataError(f"{name}: needs spread or clean_price")
    _need_values(trades, name, ["date", "bond_id"])
    trades["date"] = _dates(trades, name, "date")
    trades["volume"] = _numbers(trades, name, "volume")
    if not (trades.volume > 0).all():
        raise DataError(f"{name}: volume must be positive")
    trades[price_column] = _numbers(trades, name, price_column)

    unknown = sorted(set(trades.bond_id) - set(bonds.bond_id))
    if unknown:
        raise DataError(f"{name}: bond_id not in bonds.csv: {unknown[:5]}")
    off_calendar = sorted(set(trades.date) - set(curves))
    if off_calendar:
        raise DataError(f"{name}: no curve for dates {[str(d) for d in off_calendar[:5]]}")
    objects = {r.bond_id: to_bond(r) for r in bonds.itertuples()}
    for t in trades.itertuples():
        bond = objects[t.bond_id]
        if not bond.issue <= t.date < bond.maturity:
            raise DataError(f"{name}: {t.bond_id} traded outside its life on {t.date}")

    if price_column == "clean_price":
        try:
            trades["spread"] = [
                implied_spread(objects[t.bond_id], t.date, curves[t.date], t.clean_price)
                for t in trades.itertuples()]
        except ValueError as error:
            raise DataError(f"{name}: {error}") from error
    return trades.reset_index(drop=True)


def load_market(folder) -> tuple[Market, dict[date, ZeroCurve]]:
    """Return the market (with no hidden truth) and a zero curve per day."""
    folder = Path(folder)
    bonds = _load_bonds(folder)
    curves = _load_curves(folder)
    trades = _load_trades(folder, bonds, curves)
    calendar = pd.DataFrame({"date": sorted(curves)})
    return Market(bonds, calendar, trades, pd.DataFrame()), curves
