"""Point-in-time features. Everything uses trades dated before the valuation day."""
from datetime import date

import numpy as np
import pandas as pd

from src.valuation.baseline import ComparableBaseline

FEATURES = ("log_base", "rating_id", "sector_id", "tenor", "coupon", "frequency",
            "n_comps", "effective_n", "rel_dispersion", "days_since_own",
            "own_gap", "level_gap", "own_count_90d")


class FeatureBuilder:
    def __init__(self, bonds: pd.DataFrame, trades: pd.DataFrame):
        self.baseline = ComparableBaseline(bonds, trades)
        self._static = {r.bond_id: r for r in bonds.itertuples()}
        self._own_days = {
            bond_id: np.sort(np.array([d.toordinal() for d in group.date]))
            for bond_id, group in trades.groupby("bond_id")}

    def row(self, bond_id: str, on: date) -> dict | None:
        est = self.baseline.value(bond_id, on)
        if est is None or not est.spread > 0:
            return None
        bond = self._static[bond_id]
        base = est.spread
        days = self._own_days.get(bond_id, np.array([]))
        now = on.toordinal()
        count = np.searchsorted(days, now) - np.searchsorted(days, now - 90)
        return {
            "date": on,
            "bond_id": bond_id,
            "base": base,
            "log_base": np.log(base),
            "rating_id": bond.rating_id,
            "sector_id": bond.sector_id,
            "tenor": (bond.maturity - on).days / 365.0,
            "coupon": bond.coupon,
            "frequency": bond.frequency,
            "n_comps": est.n_comps,
            "effective_n": est.effective_n,
            "rel_dispersion": est.dispersion / base,
            "days_since_own": (np.nan if est.days_since_own_trade is None
                               else est.days_since_own_trade),
            "own_gap": self.baseline.last_own_spread(bond_id, on) / base - 1.0,
            "level_gap": self.baseline.rating_level(bond_id, on) / base - 1.0,
            "own_count_90d": int(count),
        }
