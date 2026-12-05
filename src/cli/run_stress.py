"""Run the stress scenarios and write the summary table."""
import pandas as pd

from src.cli.common import format_table, parse_args
from src.evaluation.stress import (SHOCK_DAY, noisy_trades, spread_shock, summarise,
                                   thin_liquidity, unseen_issuers)
from src.market.synth import MarketConfig, generate
from src.valuation.pipeline import Split, run


def main() -> None:
    args, layout = parse_args(__doc__)

    base = generate(MarketConfig(seed=args.seed))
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
        print(f"running: {name}", flush=True)
        rows += summarise(name, run(market, split), market, start, ids)

    table = pd.DataFrame(rows)
    out = layout.folder("stress")
    table.to_csv(out / "stress.csv", index=False)
    print(format_table(table))
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
