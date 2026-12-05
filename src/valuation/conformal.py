"""Conformalised quantile regression with a rolling window and adaptive alpha.

Score = how far the outcome falls outside [lo, hi], in units of raw width.
Groups (by staleness of the bond's own last trade) are calibrated separately.
"""
import math

import numpy as np

MIN_WIDTH = 1e-4  # 1 bp, avoids dividing by a collapsed interval


def staleness_group(days_since_own) -> np.ndarray:
    """0: traded within 5 days, 1: within 30, 2: older or never."""
    days = np.nan_to_num(np.asarray(days_since_own, dtype=float), nan=1e9)
    return np.searchsorted([5, 30], days, side="left")


def _width(quantiles: np.ndarray) -> np.ndarray:
    return np.maximum(quantiles[:, 2] - quantiles[:, 0], MIN_WIDTH)


def scores(quantiles: np.ndarray, outcome) -> np.ndarray:
    outcome = np.asarray(outcome, dtype=float)
    return np.maximum(quantiles[:, 0] - outcome, outcome - quantiles[:, 2]) / _width(quantiles)


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score, or inf if n is too small."""
    n = len(values)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    if k > n:
        return math.inf
    return float(np.partition(values, k - 1)[k - 1])


def interval(quantiles: np.ndarray, offsets: np.ndarray):
    """Widen (or shrink) raw quantiles. The median always stays inside."""
    pad = offsets * _width(quantiles)
    lo = np.minimum(quantiles[:, 0] - pad, quantiles[:, 1])
    hi = np.maximum(quantiles[:, 2] + pad, quantiles[:, 1])
    return lo, hi


class RollingConformal:
    def __init__(self, alpha: float = 0.1, window: int = 80, gamma: float = 0.01,
                 min_group: int = 100):
        self.target = alpha
        self.alpha = alpha
        self.window = window
        self.gamma = gamma
        self.min_group = min_group
        self._days: list[int] = []
        self._groups: list[int] = []
        self._scores: list[float] = []

    def add(self, day: int, groups, values) -> None:
        if self._days and day < self._days[-1]:
            raise ValueError("scores must be added in time order")
        self._days.extend([day] * len(values))
        self._groups.extend(int(g) for g in groups)
        self._scores.extend(float(v) for v in values)

    def offsets(self, day: int, groups) -> np.ndarray:
        """Offsets for `day`, using only scores from earlier days."""
        days = np.array(self._days)
        lo, hi = np.searchsorted(days, [day - self.window, day])
        past_groups = np.array(self._groups[lo:hi])
        past = np.array(self._scores[lo:hi])
        by_group = {}
        for g in set(int(x) for x in groups):
            chosen = past[past_groups == g]
            if chosen.size < self.min_group:
                chosen = past  # too thin: fall back to all groups
            by_group[g] = conformal_quantile(chosen, self.alpha)
        return np.array([by_group[int(g)] for g in groups])

    def adapt(self, missed) -> None:
        """Adaptive conformal inference: widen after misses, tighten after hits."""
        if len(missed):
            step = self.gamma * (self.target - float(np.mean(missed)))
            self.alpha = float(np.clip(self.alpha + step, 0.01, 0.5))
