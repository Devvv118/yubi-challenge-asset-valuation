"""Accuracy and coverage with confidence intervals, across seeds and levels."""
import pandas as pd

from src.evaluation.statistics import block_bootstrap, mean_interval
from src.evaluation.stress import run_scenarios
from src.market.synth import Market, MarketConfig, generate
from src.valuation.model import QuantileModel
from src.valuation.pipeline import Result, run


def run_metrics(market: Market, result: Result) -> dict[str, float]:
    grid = result.grid.merge(market.truth, on=["date", "bond_id"])
    trades = result.trades
    base = 1e4 * (grid.base - grid.true_spread).abs().mean()
    model = 1e4 * (grid["mid"] - grid.true_spread).abs().mean()
    return {
        "baseline_mae_bps": base,
        "model_mae_bps": model,
        "mae_reduction_pct": 100 * (1 - model / base),
        "next_trade_coverage_pct": 100 * trades.spread.between(trades.lo, trades.hi).mean(),
        "true_coverage_pct": 100 * grid.true_spread.between(grid.lo, grid.hi).mean(),
        "median_width_bps": 1e4 * (trades.hi - trades.lo).median(),
    }


def seed_runs(seeds, progress=None) -> pd.DataFrame:
    """One full train/calibrate/test run per independently generated market."""
    rows = []
    for seed in seeds:
        if progress:
            progress(f"validation: seed {seed}")
        market = generate(MarketConfig(seed=seed))
        rows.append({"seed": seed, **run_metrics(market, run(market))})
    return pd.DataFrame(rows)


def seed_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in runs.columns.drop("seed"):
        mean, low, high = mean_interval(runs[metric])
        rows.append({"metric": metric, "mean": mean, "ci95_low": low, "ci95_high": high,
                     "min": runs[metric].min(), "max": runs[metric].max()})
    return pd.DataFrame(rows)


def bootstrap_table(market: Market, result: Result) -> pd.DataFrame:
    """Within one market: uncertainty from which test days happened to occur."""
    grid = result.grid.merge(market.truth, on=["date", "bond_id"])
    gain = 1e4 * ((grid.base - grid.true_spread).abs() - (grid["mid"] - grid.true_spread).abs())
    trades = result.trades
    covered = 100.0 * trades.spread.between(trades.lo, trades.hi)
    rows = []
    # Grid days are 5 trading days apart: 2 of them and 10 trade days span two weeks.
    for name, values, days, block in (
            ("MAE improvement over baseline (bps)", gain, grid.day, 2),
            ("next-trade coverage (%)", covered, trades.day, 10)):
        mean, low, high = block_bootstrap(values, days, block)
        rows.append({"metric": name, "estimate": mean, "ci95_low": low, "ci95_high": high})
    return pd.DataFrame(rows)


def calibration_table(market: Market, levels=(0.70, 0.80, 0.90, 0.95),
                      progress=None) -> pd.DataFrame:
    """Nominal against observed next-trade coverage; the model is refitted per level."""
    rows = []
    for level in levels:
        if progress:
            progress(f"calibration: {level:.0%}")
        t = run(market, model=QuantileModel(alpha=round(1 - level, 4))).trades
        row = {"nominal_pct": 100 * level}
        for label, lo, hi in (("raw", "raw_lo", "raw_hi"), ("static", "lo_static", "hi_static"),
                              ("adaptive", "lo", "hi")):
            row[f"{label}_pct"] = 100 * t.spread.between(t[lo], t[hi]).mean()
        row["adaptive_width_bps"] = 1e4 * (t.hi - t.lo).median()
        rows.append(row)
    return pd.DataFrame(rows)


def stress_summary(seeds, progress=None) -> pd.DataFrame:
    """Stress scenarios repeated over several markets: mean and worst case."""
    tables = []
    for seed in seeds:
        report = (lambda name, s=seed: progress(f"stress: seed {s}, {name}")) if progress else None
        tables.append(run_scenarios(seed, report))
    return pd.concat(tables).groupby(["scenario", "period"], sort=False).agg(
        coverage_mean_pct=("coverage_adaptive_pct", "mean"),
        coverage_min_pct=("coverage_adaptive_pct", "min"),
        model_mae_mean_bps=("model_mae_bps", "mean"),
        baseline_mae_mean_bps=("baseline_mae_bps", "mean"),
        refer_mean_pct=("refer_pct", "mean"),
    ).reset_index()
