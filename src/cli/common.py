"""Arguments and printing shared by the commands."""
import argparse
from pathlib import Path

import pandas as pd

from src.paths import OutputLayout


def parse_args(description: str, extra=None) -> tuple[argparse.Namespace, OutputLayout]:
    parser = argparse.ArgumentParser(description=description)
    if extra:
        extra(parser)
    parser.add_argument("--out", default="outputs", help="output root folder")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return args, OutputLayout(Path(args.out), args.seed)


def format_table(table: pd.DataFrame) -> str:
    return table.to_string(index=False, float_format=lambda x: f"{x:.1f}")


def save_tables(tables: dict[str, pd.DataFrame], folder: Path, title: str = "{}") -> None:
    """Write each table to <folder>/<name>.csv and print it."""
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
        print(f"\n== {title.format(name)} ==")
        print(format_table(table))
