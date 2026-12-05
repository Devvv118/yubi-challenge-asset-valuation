"""Comparable-bond spread baseline using only past, observable trades.

For a target bond on date d:
  1. level(rating, t) = median spread of that rating over a short window.
  2. Each past trade becomes a ratio: spread / level(its rating, its date).
     This removes the market and rating level at the time it printed.
  3. estimate = level(target rating, now) * weighted mean of the ratios.

A stale trade therefore moves with the market. Only trades dated strictly
before d are used.
"""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BaselineConfig:
    level_window: int = 20       # calendar days
    lookback: int = 180          # calendar days
    half_life: float = 20.0      # calendar days
    tenor_scale: float = 0.5     # in log(years)
    volume_ref: float = 5e6
    w_same_bond: float = 8.0
    w_same_issuer: float = 3.0
    w_same_sector: float = 1.0   # and same rating
    w_same_rating: float = 0.4
    w_near_rating: float = 0.1   # one notch away


@dataclass(frozen=True)
class Estimate:
    spread: float
    n_comps: int
    effective_n: float                # (sum w)^2 / sum w^2
    dispersion: float                 # weighted std of adjusted spreads
    days_since_own_trade: int | None
    top_comps: tuple[tuple[str, date, float, float], ...]  # bond, date, adj spread, weight share


class ComparableBaseline:
    def __init__(self, bonds: pd.DataFrame, trades: pd.DataFrame,
                 cfg: BaselineConfig = BaselineConfig()):
        self.cfg = cfg
        self._index = {b: i for i, b in enumerate(bonds.bond_id)}
        self._ids = bonds.bond_id.to_numpy()
        self._issuer = bonds.issuer_id.to_numpy()
        self._sector = bonds.sector_id.to_numpy()
        self._rating = bonds.rating_id.to_numpy()
        self._maturity = np.array([d.toordinal() for d in bonds.maturity])

        ordered = trades.sort_values(["date", "bond_id"], kind="stable")
        self._day = np.array([d.toordinal() for d in ordered.date], dtype=np.int64)
        self._bond = np.array([self._index[b] for b in ordered.bond_id], dtype=np.int64)
        self._spread = ordered.spread.to_numpy(dtype=float)
        self._volume = ordered.volume.to_numpy(dtype=float)
        self._trade_rating = self._rating[self._bond]

        self._ratio = np.full(len(self._day), np.nan)
        for day in np.unique(self._day):
            lo, hi = np.searchsorted(self._day, [day, day + 1])
            for rating in np.unique(self._trade_rating[lo:hi]):
                level = self._level(int(rating), int(day) + 1)
                if level > 0:
                    rows = lo + np.nonzero(self._trade_rating[lo:hi] == rating)[0]
                    self._ratio[rows] = self._spread[rows] / level

    def _level(self, rating: int, before: int) -> float:
        """Median spread of a rating over the window ending before `before`.

        Falls back to the latest earlier trading day of that rating.
        """
        lo, hi = np.searchsorted(self._day, [before - self.cfg.level_window, before])
        window = self._spread[lo:hi][self._trade_rating[lo:hi] == rating]
        if window.size:
            return float(np.median(window))
        earlier = np.nonzero(self._trade_rating[:lo] == rating)[0]
        if not earlier.size:
            return np.nan
        last_day = self._day[earlier[-1]]
        return float(np.median(self._spread[earlier[self._day[earlier] == last_day]]))

    def value(self, bond_id: str, on: date, top: int = 5) -> Estimate | None:
        """Return None when there is not enough past evidence."""
        cfg = self.cfg
        target = self._index[bond_id]
        now = on.toordinal()
        if now >= self._maturity[target]:
            return None
        rating = int(self._rating[target])
        level = self._level(rating, now)
        if not level > 0:
            return None

        lo, hi = np.searchsorted(self._day, [now - cfg.lookback, now])
        bond = self._bond[lo:hi]
        notch = np.abs(self._trade_rating[lo:hi] - rating)

        # Later assignments are closer relationships and override earlier ones.
        relation = np.zeros(hi - lo)
        relation[notch == 1] = cfg.w_near_rating
        relation[notch == 0] = cfg.w_same_rating
        relation[(notch == 0) & (self._sector[bond] == self._sector[target])] = cfg.w_same_sector
        relation[self._issuer[bond] == self._issuer[target]] = cfg.w_same_issuer
        relation[bond == target] = cfg.w_same_bond

        use = np.nonzero((relation > 0) & np.isfinite(self._ratio[lo:hi]))[0]
        if not use.size:
            return None
        bond, rows = bond[use], lo + use

        tenor = (self._maturity[bond] - now) / 365.0
        own_tenor = (self._maturity[target] - now) / 365.0
        weight = (relation[use]
                  * 0.5 ** ((now - self._day[rows]) / cfg.half_life)
                  * np.exp(-np.abs(np.log(np.maximum(tenor, 0.1) / max(own_tenor, 0.1)))
                           / cfg.tenor_scale)
                  * np.minimum(np.sqrt(self._volume[rows] / cfg.volume_ref), 2.0))
        total = weight.sum()
        if not total > 0:
            return None

        adjusted = level * self._ratio[rows]
        spread = float(np.dot(weight, adjusted) / total)
        dispersion = float(np.sqrt(np.dot(weight, (adjusted - spread) ** 2) / total))

        own = np.nonzero(self._bond[:hi] == target)[0]
        since = int(now - self._day[own[-1]]) if own.size else None
        best = np.argsort(weight)[::-1][:top]
        comps = tuple((str(self._ids[bond[i]]), date.fromordinal(int(self._day[rows[i]])),
                       float(adjusted[i]), float(weight[i] / total)) for i in best)
        return Estimate(spread, int(use.size), float(total ** 2 / np.dot(weight, weight)),
                        dispersion, since, comps)

    def last_own_spread(self, bond_id: str, on: date) -> float:
        """Naive benchmark: the bond's last traded spread before `on`."""
        hi = np.searchsorted(self._day, on.toordinal())
        own = np.nonzero(self._bond[:hi] == self._index[bond_id])[0]
        return float(self._spread[own[-1]]) if own.size else np.nan

    def rating_level(self, bond_id: str, on: date) -> float:
        """Naive benchmark: the recent median spread of the bond's rating."""
        return self._level(int(self._rating[self._index[bond_id]]), on.toordinal())
