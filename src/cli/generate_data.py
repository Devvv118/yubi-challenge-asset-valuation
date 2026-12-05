"""Generate the synthetic market, write it out and sanity check it."""
import time

from src.cli.common import parse_args
from src.market.synth import BASE_CURVE, MarketConfig, generate, to_bond
from src.pricing.pricer import implied_spread


def main() -> None:
    args, layout = parse_args(__doc__)

    started = time.perf_counter()
    market = generate(MarketConfig(seed=args.seed))
    elapsed = time.perf_counter() - started

    out = layout.folder("data")
    # Hidden liquidity is kept out of the observable bond file.
    market.bonds.drop(columns="liquidity").to_csv(out / "bonds.csv", index=False)
    market.curve.to_csv(out / "curve.csv", index=False)
    market.trades.to_csv(out / "trades.csv", index=False)
    market.truth.merge(market.bonds[["bond_id", "liquidity"]], on="bond_id") \
        .to_csv(out / "truth_eval_only.csv", index=False)

    # Round trip a sample of trades: price -> spread must recover the input.
    bonds = {r.bond_id: to_bond(r) for r in market.bonds.itertuples()}
    shifts = dict(zip(market.curve.date, market.curve.level_shift))
    sample = market.trades.sample(min(500, len(market.trades)), random_state=0)
    worst = max(
        abs(implied_spread(bonds[t.bond_id], t.date,
                           BASE_CURVE.shifted(shifts[t.date]), t.clean_price) - t.spread)
        for t in sample.itertuples())

    counts = market.trades.bond_id.value_counts().reindex(market.bonds.bond_id, fill_value=0)
    print(f"bonds: {len(market.bonds)}  days: {len(market.curve)}  trades: {len(market.trades)}")
    print(f"median trades per bond: {counts.median():.0f}")
    print(f"bonds with fewer than 10 trades: {(counts < 10).mean():.1%}")
    print(f"worst round-trip spread error: {worst:.2e}")
    print(f"generation time: {elapsed:.1f}s")
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
