"""Value the bonds in user-supplied CSV files (see src/market/loader.py)."""
import argparse
import sys
from pathlib import Path

from src.cli.common import save_tables
from src.evaluation.external import value_market
from src.market.loader import DataError, load_market
from src.valuation.breaker import BreakerConfig


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True,
                        help="folder with bonds.csv, trades.csv and curve.csv")
    parser.add_argument("--out", default="outputs/external", help="output folder")
    parser.add_argument("--breaker", action="store_true",
                        help="enable the shock circuit breaker")
    args = parser.parse_args(argv)

    try:
        market, curves = load_market(args.data)
        valuations, coverage = value_market(
            market, curves, breaker=BreakerConfig() if args.breaker else None)
    except DataError as error:
        sys.exit(f"error: {error}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    valuations.to_csv(out / "valuations.csv", index=False)
    save_tables({"coverage_overall": coverage}, out)
    print(f"\nvaluation date: {market.curve.date.iloc[-1]}   bonds: {len(valuations)}")
    print(valuations.flag.value_counts().to_string())
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
