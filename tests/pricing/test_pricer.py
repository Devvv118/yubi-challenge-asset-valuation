import math
from datetime import date, timedelta

import pytest

from src.pricing.curve import ZeroCurve
from src.pricing.pricer import Bond, clean_price, dirty_price, implied_spread, spread_duration

SETTLE = date(2025, 3, 10)
CURVE = ZeroCurve((0.5, 2.0, 10.0), (0.060, 0.065, 0.070))
FLAT_ZERO = ZeroCurve((1.0,), (0.0,))


def bond(**kw):
    args = dict(bond_id="T", issue=date(2024, 1, 15), maturity=date(2030, 1, 15),
                coupon=0.08, frequency=2, day_count="30/360")
    args.update(kw)
    return Bond(**args)


def test_undiscounted_price_is_sum_of_cashflows():
    b = bond()
    # 10 remaining semiannual coupons of 4, plus principal
    assert dirty_price(b, SETTLE, FLAT_ZERO, 0.0) == pytest.approx(140.0)


def test_zero_coupon_closed_form():
    b = bond(coupon=0.0)
    t = (b.maturity - SETTLE).days / 365.0
    expected = 100 * math.exp(-0.05 * t)
    assert dirty_price(b, SETTLE, FLAT_ZERO, 0.05) == pytest.approx(expected)


def test_accrued_resets_on_coupon_date():
    b = bond()
    assert b.accrued(date(2025, 7, 15)) == 0.0
    assert b.accrued(date(2025, 4, 15)) == pytest.approx(2.0)


def test_dirty_price_drops_by_coupon_on_payment_date():
    b = bond()
    pay = date(2025, 7, 15)
    before = dirty_price(b, pay - timedelta(days=1), FLAT_ZERO, 0.0)
    after = dirty_price(b, pay, FLAT_ZERO, 0.0)
    assert before - after == pytest.approx(4.0)


@pytest.mark.parametrize("day_count", ["30/360", "ACT/365F", "ACT/ACT"])
@pytest.mark.parametrize("spread", [-0.01, 0.0, 0.02, 0.50])
def test_price_spread_round_trip(day_count, spread):
    b = bond(day_count=day_count)
    price = clean_price(b, SETTLE, CURVE, spread)
    assert implied_spread(b, SETTLE, CURVE, price) == pytest.approx(spread, abs=1e-9)


def test_price_strictly_decreases_with_spread():
    b = bond()
    prices = [clean_price(b, SETTLE, CURVE, s / 1000) for s in range(0, 100, 5)]
    assert all(x > y for x, y in zip(prices, prices[1:]))


def test_spread_duration_matches_finite_difference():
    b, s, h = bond(), 0.02, 1e-6
    up = dirty_price(b, SETTLE, CURVE, s + h)
    down = dirty_price(b, SETTLE, CURVE, s - h)
    numeric = -(up - down) / (2 * h) / dirty_price(b, SETTLE, CURVE, s)
    assert spread_duration(b, SETTLE, CURVE, s) == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("settle", [date(2023, 12, 31), date(2030, 1, 15)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(ValueError):
        bond().cashflows(settle)


@pytest.mark.parametrize("price", [0.0, -5.0, 1e9])
def test_unsolvable_price_rejected(price):
    with pytest.raises(ValueError):
        implied_spread(bond(), SETTLE, CURVE, price)
