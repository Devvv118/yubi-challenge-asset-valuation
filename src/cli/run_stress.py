"""Run the stress scenarios and write the summary table."""
from src.cli.common import format_table, parse_args
from src.evaluation.stress import run_scenarios


def main() -> None:
    args, layout = parse_args(__doc__)
    table = run_scenarios(args.seed, lambda name: print(f"running: {name}", flush=True))
    out = layout.folder("stress")
    table.to_csv(out / "stress.csv", index=False)
    print(format_table(table))
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
