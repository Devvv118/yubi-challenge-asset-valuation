"""Train, calibrate and value on a supplied market that has no hidden truth."""
from datetime import date

import pandas as pd

from src.evaluation.reports import coverage_table, latest_valuations
from src.market.loader import DataError
from src.market.synth import Market
from src.valuation.breaker import BreakerConfig
from src.valuation.pipeline import Split, run

MIN_TRAIN, MIN_CALIBRATE = 500, 100


def proportional_split(market: Market) -> Split:
    """The default split's proportions, with the last day always valued."""
    days = list(market.curve.date)
    n, ref = len(days), Split()
    warmup, calibrate, test = (round(n * k / 504)
                               for k in (ref.warmup, ref.calibrate, ref.test))
    if not 0 < warmup < calibrate < test < n:
        raise DataError(f"too few trading days: {n}")
    counts = [int(((market.trades.date >= days[a]) & (market.trades.date < days[b])).sum())
              for a, b in ((warmup, calibrate), (calibrate, test))]
    tested = int((market.trades.date >= days[test]).sum())
    if counts[0] < MIN_TRAIN or counts[1] < MIN_CALIBRATE or not tested:
        raise DataError(
            f"too few trades: {counts[0]} to train (need {MIN_TRAIN}), "
            f"{counts[1]} to calibrate (need {MIN_CALIBRATE}), {tested} to test (need 1)")
    # One sampled grid at the first test day and one at the last day.
    return Split(warmup, calibrate, test, eval_every=max(1, n - 1 - test))


def value_market(market: Market, curves: dict, breaker: BreakerConfig | None = None):
    """Return (one row per live bond on the last day, test-period coverage)."""
    split = proportional_split(market)
    result = run(market, split, breaker=breaker)
    day: date = market.curve.date.iloc[-1]
    live = market.bonds[(market.bonds.issue <= day) & (market.bonds.maturity > day)]
    if live.empty:
        raise DataError(f"no bond is live on {day}")
    grid = result.grid[(result.grid.date == day) & result.grid.bond_id.isin(live.bond_id)]
    valued = latest_valuations(market, grid, curves) if len(grid) else pd.DataFrame(
        columns=["date", "bond_id", "flag"])
    # Bonds without enough past evidence are still listed, never silently dropped.
    missing = live.bond_id[~live.bond_id.isin(valued.bond_id)]
    if len(missing):
        rest = pd.DataFrame({"date": day, "bond_id": missing, "flag": "refer to human"})
        valued = pd.concat([valued, rest], ignore_index=True) if len(valued) else rest
    return valued.sort_values("bond_id", ignore_index=True), coverage_table(result.trades)
