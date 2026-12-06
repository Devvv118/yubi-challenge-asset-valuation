"""Report tables built from a pipeline result."""
import pandas as pd

from src.market.synth import BASE_CURVE, to_bond
from src.pricing.pricer import clean_price


def coverage_table(trades: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Coverage and width on test-period trades, for three interval types."""
    groups = trades.groupby(by) if by else [("all", trades)]
    rows = []
    for name, g in groups:
        for label, lo, hi in (("raw quantiles", "raw_lo", "raw_hi"),
                              ("static conformal", "lo_static", "hi_static"),
                              ("adaptive conformal", "lo", "hi")):
            rows.append({"group": name, "interval": label, "n": len(g),
                         "coverage_pct": 100 * g.spread.between(g[lo], g[hi]).mean(),
                         "median_width_bps": 1e4 * (g[hi] - g[lo]).median()})
    return pd.DataFrame(rows)


def truth_table(grid: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Error and coverage against the hidden true spread."""
    groups = grid.groupby(by, observed=True) if by else [("all", grid)]
    return pd.DataFrame([{
        "group": name, "n": len(g),
        "baseline_mae_bps": 1e4 * (g.base - g.true_spread).abs().mean(),
        "model_mae_bps": 1e4 * (g["mid"] - g.true_spread).abs().mean(),
        "true_coverage_pct": 100 * g.true_spread.between(g.lo, g.hi).mean(),
        "median_width_bps": 1e4 * (g.hi - g.lo).median(),
    } for name, g in groups])


def latest_valuations(market, grid: pd.DataFrame, curves: dict | None = None) -> pd.DataFrame:
    """Price and price range on the last sampled day (wider spread, lower price)."""
    day = grid.date.max()
    if curves is None:  # synthetic market: a level shift of the base curve
        shift = dict(zip(market.curve.date, market.curve.level_shift))[day]
        curve = BASE_CURVE.shifted(float(shift))
    else:
        curve = curves[day]
    bonds = {r.bond_id: to_bond(r) for r in market.bonds.itertuples()}
    rows = []
    for r in grid[grid.date == day].itertuples():
        # Clip to the solver's range so unbounded intervals stay printable.
        mid, lo, hi = (min(max(s, -0.5), 5.0) for s in (r.mid, r.lo, r.hi))
        rows.append({
            "date": day, "bond_id": r.bond_id, "spread_bps": 1e4 * mid,
            "spread_lo_bps": 1e4 * r.lo, "spread_hi_bps": 1e4 * r.hi,
            "clean_price": clean_price(bonds[r.bond_id], day, curve, mid),
            "price_lo": clean_price(bonds[r.bond_id], day, curve, hi),
            "price_hi": clean_price(bonds[r.bond_id], day, curve, lo),
            "flag": r.flag,
        })
    return pd.DataFrame(rows)
