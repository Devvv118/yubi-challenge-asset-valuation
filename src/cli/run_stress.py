"""Run the stress scenarios and write the summary table."""
from src.cli.common import format_table, parse_args
from src.evaluation.stress import run_scenarios
from src.valuation.breaker import BreakerConfig


def main() -> None:
    args, layout = parse_args(__doc__, lambda p: p.add_argument(
        "--breaker", action="store_true", help="enable the shock circuit breaker"))
    table = run_scenarios(args.seed, lambda name: print(f"running: {name}", flush=True),
                          BreakerConfig() if args.breaker else None)
    out = layout.folder("stress")
    name = "stress_breaker.csv" if args.breaker else "stress.csv"
    table.to_csv(out / name, index=False)
    print(format_table(table))
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
