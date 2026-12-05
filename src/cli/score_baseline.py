"""Value bonds with the comparable-bond baseline and score it."""
import time

from src.cli.common import parse_args, save_tables
from src.evaluation.metrics import add_liquidity_bucket, error_table, run_estimates
from src.market.synth import MarketConfig, generate
from src.valuation.baseline import ComparableBaseline

WARMUP_DAYS = 60
EVERY = 5


def main() -> None:
    args, layout = parse_args(__doc__)

    market = generate(MarketConfig(seed=args.seed))
    observable = market.bonds.drop(columns="liquidity")
    model = ComparableBaseline(observable, market.trades)
    days = list(market.curve.date)[WARMUP_DAYS::EVERY]

    started = time.perf_counter()
    estimates = run_estimates(model, list(observable.bond_id), days)
    elapsed = time.perf_counter() - started

    scored = add_liquidity_bucket(
        estimates.merge(market.truth, on=["date", "bond_id"])
        .merge(market.bonds[["bond_id", "rating", "liquidity"]], on="bond_id"))

    out = layout.folder("baseline")
    estimates.to_csv(out / "baseline_estimates.csv", index=False)
    save_tables({"baseline_error_overall": error_table(scored),
                 "baseline_error_liquidity": error_table(scored, "liquidity_bucket"),
                 "baseline_error_rating": error_table(scored, "rating")}, out)

    print(f"\nvaluations: {len(estimates)}  without an estimate: {estimates.baseline.isna().mean():.2%}")
    print(f"time: {elapsed:.1f}s  ({1e3 * elapsed / len(estimates):.2f} ms per valuation, "
          "includes naive benchmarks)")
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
