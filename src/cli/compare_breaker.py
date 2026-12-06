"""Compare stress results with the shock circuit breaker off and on (slow)."""
from src.cli.common import format_table, parse_args
from src.evaluation.stress import compare_breaker


def main() -> None:
    args, layout = parse_args(__doc__)
    table = compare_breaker(args.seed, lambda name: print(f"running: {name}", flush=True))
    out = layout.folder("stress")
    table.to_csv(out / "breaker_comparison.csv", index=False)
    print(format_table(table))
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
