"""Synthetic illiquid bond market with a known hidden true spread.

true spread = rating base * term factor * exp(market + sector + issuer)
              + liquidity premium

`trades` is what a model may see. `truth` is for evaluation only.
"""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from src.pricing.curve import ZeroCurve
from src.pricing.pricer import Bond, clean_price

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B")
RATING_BASE = (0.0040, 0.0065, 0.0100, 0.0170, 0.0320, 0.0520)
RATING_PROBS = (0.08, 0.17, 0.27, 0.28, 0.13, 0.07)
SECTORS = ("Banking", "NBFC", "Infrastructure", "Energy", "Manufacturing", "Technology")
BASE_CURVE = ZeroCurve((0.25, 1.0, 2.0, 5.0, 10.0, 20.0),
                       (0.064, 0.065, 0.066, 0.068, 0.070, 0.072))


@dataclass(frozen=True)
class MarketConfig:
    n_issuers: int = 100
    n_bonds: int = 500
    n_days: int = 504
    start: date = date(2024, 12, 2)
    seed: int = 42


@dataclass(frozen=True)
class Market:
    bonds: pd.DataFrame
    curve: pd.DataFrame   # date, level shift applied to BASE_CURVE
    trades: pd.DataFrame  # observable
    truth: pd.DataFrame   # hidden: date, bond_id, true_spread


def term_factor(years):
    return 0.7 + 0.25 * np.log1p(years)


def liquidity_premium(liquidity):
    return 0.004 * (1.0 - liquidity) ** 2


# First-Order Autoregressive model
def _ar1(rng, n_days: int, n_series: int, phi: float, sigma: float) -> np.ndarray:
    """Stationary AR(1) paths, shape (n_days, n_series)."""
    shocks = rng.standard_normal((n_days, n_series)) * sigma
    path = np.empty_like(shocks)
    path[0] = shocks[0] / np.sqrt(1.0 - phi ** 2)
    for i in range(1, n_days):
        path[i] = phi * path[i - 1] + shocks[i]
    return path


def to_bond(row) -> Bond:
    return Bond(row.bond_id, row.issue, row.maturity, row.coupon,
                int(row.frequency), row.day_count)


def _make_bonds(cfg: MarketConfig, rng, end: date) -> pd.DataFrame:
    issuer_rating = rng.choice(len(RATINGS), cfg.n_issuers, p=RATING_PROBS)
    issuer_sector = rng.integers(len(SECTORS), size=cfg.n_issuers)
    rows = []
    for i in range(cfg.n_bonds):
        issuer = int(rng.integers(cfg.n_issuers))
        rating = int(issuer_rating[issuer])
        issue = cfg.start - relativedelta(days=int(rng.integers(30, 1800)))
        maturity = end + relativedelta(days=int(rng.integers(180, 3650)))
        coupon = 0.067 + RATING_BASE[rating] + float(rng.normal(0, 0.004))
        rows.append({
            "bond_id": f"B{i:04d}",
            "issuer_id": issuer,
            "sector_id": int(issuer_sector[issuer]),
            "sector": SECTORS[issuer_sector[issuer]],
            "rating_id": rating,
            "rating": RATINGS[rating],
            "issue": issue,
            "maturity": maturity,
            "coupon": round(coupon, 4),
            "frequency": int(rng.choice((1, 2, 4))),
            "day_count": str(rng.choice(("30/360", "ACT/365F", "ACT/ACT"))),
            "liquidity": float(rng.beta(1.2, 3.0)),
        })
    return pd.DataFrame(rows)


def generate(cfg: MarketConfig = MarketConfig()) -> Market:
    rng = np.random.default_rng(cfg.seed)
    days = [d.date() for d in pd.bdate_range(cfg.start, periods=cfg.n_days)]
    bonds = _make_bonds(cfg, rng, days[-1])

    market = _ar1(rng, cfg.n_days, 1, 0.99, 0.015)
    sector = _ar1(rng, cfg.n_days, len(SECTORS), 0.985, 0.010)
    issuer = _ar1(rng, cfg.n_days, cfg.n_issuers, 0.98, 0.025)
    level = _ar1(rng, cfg.n_days, 1, 0.995, 0.0004)[:, 0]

    # True spread for every bond on every day, shape (n_days, n_bonds).
    ordinals = np.array([d.toordinal() for d in days])
    maturities = np.array([d.toordinal() for d in bonds.maturity])
    years = (maturities[None, :] - ordinals[:, None]) / 365.0
    factor = np.exp(market + sector[:, bonds.sector_id] + issuer[:, bonds.issuer_id])
    liq = bonds.liquidity.to_numpy()
    true_spread = (np.array(RATING_BASE)[bonds.rating_id] * term_factor(years) * factor
                   + liquidity_premium(liq))

    # Sparse, noisy trades: illiquid bonds trade rarely and noisily.
    traded = rng.random(true_spread.shape) < 0.005 + 0.6 * liq ** 2
    day_idx, bond_idx = np.nonzero(traded)
    n = len(day_idx)
    side = rng.choice((-1, 1), n)
    illiq = 1.0 - liq[bond_idx]
    observed = (true_spread[day_idx, bond_idx]
                + side * (0.0003 + 0.0015 * illiq)
                + 0.0004 * (1.0 + 2.0 * illiq) * rng.standard_t(4, n))
    volume = np.round(rng.lognormal(np.log(5e6), 1.0, n), -3)

    bond_objects = [to_bond(r) for r in bonds.itertuples()]
    curves = [BASE_CURVE.shifted(float(x)) for x in level]
    prices = [clean_price(bond_objects[b], days[d], curves[d], float(s))
              for d, b, s in zip(day_idx, bond_idx, observed)]

    trades = pd.DataFrame({
        "date": [days[d] for d in day_idx],
        "bond_id": bonds.bond_id.to_numpy()[bond_idx],
        "side": side,
        "volume": volume,
        "clean_price": prices,
        "spread": observed,
    })
    truth = pd.DataFrame({
        "date": np.repeat(np.array(days, dtype=object), cfg.n_bonds),
        "bond_id": np.tile(bonds.bond_id.to_numpy(), cfg.n_days),
        "true_spread": true_spread.ravel(),
    })
    curve = pd.DataFrame({"date": days, "level_shift": level})
    # Liquidity drives the simulation but is not directly observable.
    return Market(bonds, curve, trades, truth)
