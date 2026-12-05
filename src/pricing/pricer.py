"""Deterministic bond pricing from a zero curve plus a flat credit spread.

All rates and spreads are decimals (0.01 = 100 bps). Prices are per `face`.
Settlement equals the valuation date.
"""
from dataclasses import dataclass
from datetime import date
from functools import cached_property

import numpy as np

from src.pricing.conventions import DAY_COUNTS, Period, schedule, year_fraction
from src.pricing.curve import ZeroCurve


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue: date
    maturity: date
    coupon: float
    frequency: int = 2
    day_count: str = "30/360"
    face: float = 100.0

    def __post_init__(self):
        if self.day_count not in DAY_COUNTS:
            raise ValueError(f"unknown day count: {self.day_count}")
        if self.coupon < 0 or self.face <= 0:
            raise ValueError("coupon must be >= 0 and face > 0")

    @cached_property
    def periods(self) -> tuple[Period, ...]:
        return schedule(self.issue, self.maturity, self.frequency)

    def _coupon_amount(self, period: Period, upto: date) -> float:
        return self.face * self.coupon * year_fraction(
            period.start, upto, self.day_count,
            period.ref_start, period.end, self.frequency)

    def _check_settlement(self, settle: date) -> None:
        if not self.issue <= settle < self.maturity:
            raise ValueError(f"{self.bond_id}: settlement {settle} outside bond life")

    def cashflows(self, settle: date) -> list[tuple[date, float]]:
        """Payments strictly after settlement."""
        self._check_settlement(settle)
        flows = [(p.end, self._coupon_amount(p, p.end))
                 for p in self.periods if p.end > settle]
        last_date, last_amount = flows[-1]
        flows[-1] = (last_date, last_amount + self.face)
        return flows

    def accrued(self, settle: date) -> float:
        self._check_settlement(settle)
        for p in self.periods:
            if p.start <= settle < p.end:
                return self._coupon_amount(p, settle)
        raise AssertionError("schedule does not cover settlement")


def _discount_inputs(bond: Bond, settle: date, curve: ZeroCurve):
    flows = bond.cashflows(settle)
    t = np.array([(d - settle).days / 365.0 for d, _ in flows])
    amounts = np.array([a for _, a in flows])
    return t, amounts * np.exp(-curve.zero(t) * t)


def dirty_price(bond: Bond, settle: date, curve: ZeroCurve, spread: float) -> float:
    t, pv = _discount_inputs(bond, settle, curve)
    return float(np.sum(pv * np.exp(-spread * t)))


def clean_price(bond: Bond, settle: date, curve: ZeroCurve, spread: float) -> float:
    return dirty_price(bond, settle, curve, spread) - bond.accrued(settle)


def spread_duration(bond: Bond, settle: date, curve: ZeroCurve, spread: float) -> float:
    """-(1/P) dP/ds, using the dirty price."""
    t, pv = _discount_inputs(bond, settle, curve)
    discounted = pv * np.exp(-spread * t)
    return float(np.sum(t * discounted) / np.sum(discounted))


def implied_spread(bond: Bond, settle: date, curve: ZeroCurve, clean: float,
                   lo: float = -0.5, hi: float = 5.0, tol: float = 1e-12) -> float:
    """Invert clean price to spread by bisection (price is monotone in spread)."""
    if not clean > 0:  # also rejects NaN
        raise ValueError(f"{bond.bond_id}: clean price must be positive, got {clean}")
    t, pv = _discount_inputs(bond, settle, curve)
    target = clean + bond.accrued(settle)

    def price(s: float) -> float:
        return float(np.sum(pv * np.exp(-s * t)))

    if not price(hi) <= target <= price(lo):
        raise ValueError(f"{bond.bond_id}: price {clean} outside solvable range")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if price(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
