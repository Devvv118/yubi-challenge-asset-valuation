"""Build the HTML valuation explorer."""
from src.cli.common import parse_args
from src.market.synth import MarketConfig, generate
from src.ui.explorer import build_page
from src.valuation.pipeline import run


def main() -> None:
    args, layout = parse_args(__doc__)
    market = generate(MarketConfig(seed=args.seed))
    page = layout.folder("ui") / "valuations.html"
    page.write_text(build_page(market, run(market).grid), encoding="utf-8")
    print(f"open {page} in a browser")


if __name__ == "__main__":
    main()
