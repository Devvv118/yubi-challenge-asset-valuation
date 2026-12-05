"""Score estimates against the hidden truth. Models must not import this."""
import numpy as np
import pandas as pd

from src.valuation.baseline import ComparableBaseline

METHODS = ("baseline", "last_trade", "rating_median")


def run_estimates(model: ComparableBaseline, bond_ids, days) -> pd.DataFrame:
    rows = []
    for day in days:
        for bond_id in bond_ids:
            est = model.value(bond_id, day)
            rows.append({
                "date": day,
                "bond_id": bond_id,
                "baseline": est.spread if est else np.nan,
                "last_trade": model.last_own_spread(bond_id, day),
                "rating_median": model.rating_level(bond_id, day),
                "effective_n": est.effective_n if est else 0.0,
                "dispersion": est.dispersion if est else np.nan,
                "days_since_own_trade": est.days_since_own_trade if est else None,
            })
    return pd.DataFrame(rows)


def error_table(scored: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Absolute spread error in bps. Methods are compared on identical rows."""
    common = scored.dropna(subset=list(METHODS))
    groups = common.groupby(by, observed=True) if by else [("all", common)]
    rows = []
    for name, group in groups:
        for method in METHODS:
            error = (group[method] - group.true_spread).abs() * 1e4
            rows.append({"group": name, "method": method, "n": len(group),
                         "mae_bps": error.mean(), "median_bps": error.median(),
                         "p90_bps": error.quantile(0.9)})
    return pd.DataFrame(rows)


def add_liquidity_bucket(frame: pd.DataFrame) -> pd.DataFrame:
    """Quartiles of the hidden liquidity, for reporting only."""
    return frame.assign(liquidity_bucket=pd.qcut(
        frame.liquidity, 4, labels=["1 least liquid", "2", "3", "4 most liquid"]))
