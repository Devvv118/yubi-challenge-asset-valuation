"""Stress scenarios. Training and calibration use normal data unless stated."""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.market.synth import Market, MarketConfig, generate
from src.valuation.breaker import BreakerConfig
from src.valuation.pipeline import Split, run

SHOCK_DAY = 450
SHOCK = 0.02  # +200 bps


def spread_shock(market: Market, day, size: float = SHOCK) -> Market:
    """Every true and traded spread jumps by `size` from `day` onwards."""
    trades, truth = market.trades.copy(), market.truth.copy()
    trades.loc[trades.date >= day, "spread"] += size
    truth.loc[truth.date >= day, "true_spread"] += size
    return replace(market, trades=trades.drop(columns="clean_price"), truth=truth)


def noisy_trades(market: Market, day, scale: float = 0.002, seed: int = 1) -> Market:
    """Extra heavy-tailed trade noise from `day` onwards."""
    trades = market.trades.copy()
    late = trades.date >= day
    noise = np.random.default_rng(seed).standard_t(3, int(late.sum())) * scale
    trades.loc[late, "spread"] += noise
    return replace(market, trades=trades.drop(columns="clean_price"))


def thin_liquidity(market: Market, day, keep: float = 0.3, seed: int = 1) -> Market:
    """Most trades disappear from `day` onwards."""
    draw = np.random.default_rng(seed).random(len(market.trades))
    return replace(market, trades=market.trades[(market.trades.date < day) | (draw < keep)])


def unseen_issuers(market: Market, day, share: float = 0.1, seed: int = 1):
    """Hide all history of some issuers before `day` (cold start)."""
    issuers = market.bonds.issuer_id.unique()
    chosen = np.random.default_rng(seed).choice(
        issuers, max(1, int(share * len(issuers))), replace=False)
    ids = set(market.bonds.bond_id[market.bonds.issuer_id.isin(chosen)])
    hidden = market.trades.bond_id.isin(ids) & (market.trades.date < day)
    return replace(market, trades=market.trades[~hidden]), ids


def summarise(name: str, result, market: Market, start_day, bond_ids=None) -> list[dict]:
    """Score from `start_day`: first 10 trading days, then the remainder."""
    later = [d for d in market.curve.date if d >= start_day]
    cut = later[min(10, len(later) - 1)]
    trades = result.trades[result.trades.date >= start_day]
    grid = result.grid[result.grid.date >= start_day].merge(market.truth, on=["date", "bond_id"])
    if bond_ids is not None:
        trades = trades[trades.bond_id.isin(bond_ids)]
        grid = grid[grid.bond_id.isin(bond_ids)]
    rows = []
    for period, t_mask, g_mask in (
            ("first 10 days", trades.date < cut, grid.date < cut),
            ("after", trades.date >= cut, grid.date >= cut)):
        t, g = trades[t_mask], grid[g_mask]
        rows.append({
            "scenario": name, "period": period, "trades": len(t),
            "coverage_static_pct": 100 * t.spread.between(t.lo_static, t.hi_static).mean(),
            "coverage_adaptive_pct": 100 * t.spread.between(t.lo, t.hi).mean(),
            "baseline_mae_bps": 1e4 * (g.base - g.true_spread).abs().mean(),
            "model_mae_bps": 1e4 * (g["mid"] - g.true_spread).abs().mean(),
            "refer_pct": 100 * (g.flag == "refer to human").mean(),
        })
    return rows


def run_scenarios(seed: int, progress=None,
                  breaker: BreakerConfig | None = None) -> pd.DataFrame:
    """Run every scenario on the market with this seed."""
    base = generate(MarketConfig(seed=seed))
    days = list(base.curve.date)
    split = Split(eval_every=2)
    shock_day, test_day = days[SHOCK_DAY], days[split.test]
    cold, cold_ids = unseen_issuers(base, test_day)

    scenarios = (
        ("normal", base, shock_day, None),
        ("spread shock +200bps", spread_shock(base, shock_day), shock_day, None),
        ("extra trade noise", noisy_trades(base, shock_day), shock_day, None),
        ("70% fewer trades", thin_liquidity(base, shock_day), shock_day, None),
        ("unseen issuers", cold, test_day, cold_ids),
    )
    rows = []
    for name, market, start, ids in scenarios:
        if progress:
            progress(name)
        rows += summarise(name, run(market, split, breaker=breaker), market, start, ids)
    return pd.DataFrame(rows)


def compare_breaker(seed: int, progress=None) -> pd.DataFrame:
    """Circuit breaker off and on, for shocks of several sizes and controls."""
    base = generate(MarketConfig(seed=seed))
    day = list(base.curve.date)[SHOCK_DAY]
    split = Split(eval_every=2)
    scenarios = (
        ("normal", base),
        ("spread shock +100bps", spread_shock(base, day, 0.01)),
        ("spread shock +200bps", spread_shock(base, day)),
        ("spread shock +400bps", spread_shock(base, day, 0.04)),
        ("spread shock -30bps", spread_shock(base, day, -0.003)),
        ("extra trade noise", noisy_trades(base, day)),
        ("70% fewer trades", thin_liquidity(base, day)),
    )
    rows = []
    for name, market in scenarios:
        if progress:
            progress(name)
        for label, cfg in (("off", None), ("on", BreakerConfig())):
            for row in summarise(name, run(market, split, breaker=cfg), market, day):
                rows.append({"breaker": label, **row})
    return pd.DataFrame(rows)
