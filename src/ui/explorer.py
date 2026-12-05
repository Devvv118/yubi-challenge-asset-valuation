"""Fill the HTML template with valuations and their comparables."""
import json
from pathlib import Path

import pandas as pd

from src.evaluation.reports import latest_valuations
from src.market.synth import Market
from src.valuation.features import FeatureBuilder

TEMPLATE = Path(__file__).with_name("template.html")


def build_page(market: Market, grid: pd.DataFrame) -> str:
    table = latest_valuations(market, grid)
    day = table.date.iloc[0]
    builder = FeatureBuilder(market.bonds.drop(columns="liquidity"), market.trades)
    rating = dict(zip(market.bonds.bond_id, market.bonds.rating))
    rows = []
    for record in table.drop(columns="date").to_dict("records"):
        # Non-finite bounds are not valid JSON.
        record = {k: (None if isinstance(v, float) and abs(v) == float("inf") else v)
                  for k, v in record.items()}
        comps = builder.baseline.value(record["bond_id"], day).top_comps
        record["rating"] = rating[record["bond_id"]]
        record["comps"] = [[b, d.isoformat(), 1e4 * s, 100 * w] for b, d, s, w in comps]
        rows.append(record)
    payload = json.dumps({"date": day.isoformat(), "rows": rows}, allow_nan=False)
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload)
