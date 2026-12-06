"""Rule-based circuit breaker for sudden market-wide spread moves. Off by default.

It trips when one day's trades miss the quoted ranges far more often than the
target miss rate allows, mostly on one side. From the next day, while tripped:
  1. quotes are shifted by the median residual of the latest trading days,
  2. a fresh calibrator learns from post-break trades only,
  3. every valuation is referred to a human.
It releases after several calm days, once the shift has become small.
The shift size is always measured from trades; no shock size is assumed.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from src.valuation.conformal import RollingConformal, scores


@dataclass(frozen=True)
class BreakerConfig:
    min_trades: int = 10         # fewer trades in a day cannot trip it
    p_value: float = 0.001       # binomial tail probability of the miss count
    one_sided: float = 0.8       # share of misses on the same side
    shift_days: int = 2          # trading days used to measure the shift
    calm_days: int = 5           # consecutive calm days before release
    release_shift: float = 0.25  # release when |shift| <= this share of raw width


def is_breach(lo, hi, outcome, miss: float, cfg: BreakerConfig = BreakerConfig()) -> bool:
    """Too many misses for the target rate, and mostly in one direction."""
    outcome = np.asarray(outcome, dtype=float)
    above = int(np.sum(outcome > np.asarray(hi)))
    below = int(np.sum(outcome < np.asarray(lo)))
    total = above + below
    if len(outcome) < cfg.min_trades or total == 0:
        return False
    unlikely = binom.sf(total - 1, len(outcome), miss) < cfg.p_value
    return bool(unlikely and max(above, below) >= cfg.one_sided * total)


class ShockBreaker:
    def __init__(self, miss: float, window: int, min_scores: int,
                 cfg: BreakerConfig = BreakerConfig()):
        self.miss = miss
        self.window = window
        self.min_scores = min_scores
        self.cfg = cfg
        self.tripped = False
        self.shift = 0.0
        self.trips = 0
        self._clear()

    def _clear(self) -> None:
        self._fresh = RollingConformal(self.miss, window=self.window,
                                       min_group=self.min_scores)
        self._count = 0
        self._calm = 0
        self._residuals: list[np.ndarray] = []

    @property
    def ready(self) -> bool:
        """Enough post-break scores to calibrate on them alone."""
        return self._count >= self.min_scores

    def adjust(self, quantiles: np.ndarray) -> np.ndarray:
        return quantiles + self.shift if self.tripped else quantiles

    def calibrator(self, normal: RollingConformal) -> RollingConformal:
        """The calibrator to quote with today."""
        return self._fresh if self.tripped and self.ready else normal

    def observe(self, day: int, groups, quantiles, lo, hi, outcome,
                normal: RollingConformal) -> RollingConformal:
        """Update after today's outcomes. `quantiles` are unshifted model output.

        Returns the normal calibrator to use from now on: on release this is the
        post-break one, so pre-break scores are dropped.
        """
        outcome = np.asarray(outcome, dtype=float)
        breach = is_breach(lo, hi, outcome, self.miss, self.cfg)
        residual = outcome - quantiles[:, 1]

        if not self.tripped:
            if breach:
                self.tripped = True
                self.trips += 1
                self._clear()
                self._residuals = [residual]
                self.shift = float(np.median(residual))
            return normal

        if breach:  # moved again: what was learnt since the last break is stale
            self._clear()
        else:
            self._calm += 1
            quoted = self.adjust(quantiles)
            if self.ready:
                self._fresh.adapt((outcome < lo) | (outcome > hi))
            self._fresh.add(day, groups, scores(quoted, outcome))
            self._count += len(outcome)
        self._residuals = (self._residuals + [residual])[-self.cfg.shift_days:]
        self.shift = float(np.median(np.concatenate(self._residuals)))

        width = float(np.median(quantiles[:, 2] - quantiles[:, 0]))
        if (self._calm >= self.cfg.calm_days and self.ready
                and abs(self.shift) <= self.cfg.release_shift * width):
            released = self._fresh
            self.tripped = False
            self.shift = 0.0
            self._clear()
            return released
        return normal
