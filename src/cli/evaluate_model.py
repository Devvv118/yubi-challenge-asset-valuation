"""Train, calibrate and test the quantile model, then report."""
import time

from src.cli.common import parse_args, save_tables
from src.evaluation.metrics import add_liquidity_bucket
from src.evaluation.reports import coverage_table, latest_valuations, truth_table
from src.market.synth import MarketConfig, generate
from src.valuation.pipeline import run


def main() -> None:
    args, layout = parse_args(__doc__)

    started = time.perf_counter()
    market = generate(MarketConfig(seed=args.seed))
    result = run(market)

    grid = add_liquidity_bucket(
        result.grid.merge(market.truth, on=["date", "bond_id"])
        .merge(market.bonds[["bond_id", "liquidity"]], on="bond_id"))

    out = layout.folder("model")
    save_tables({
        "coverage_overall": coverage_table(result.trades),
        "coverage_staleness": coverage_table(result.trades, "group"),
        "coverage_rating": coverage_table(result.trades, "rating_id"),
        "truth_overall": truth_table(grid),
        "truth_liquidity": truth_table(grid, "liquidity_bucket"),
        "truth_flag": truth_table(grid, "flag"),
    }, out)
    latest_valuations(market, result.grid).to_csv(out / "latest_valuations.csv", index=False)
    print(f"\ntarget coverage: 90%   total time: {time.perf_counter() - started:.1f}s")
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
