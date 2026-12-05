from datetime import date

import pytest

from src.pricing.conventions import schedule, year_fraction


def yf(start, end, convention):
    return year_fraction(start, end, convention, start, end, 2)


def test_thirty_360():
    assert yf(date(2025, 1, 15), date(2025, 7, 15), "30/360") == 0.5
    assert yf(date(2025, 1, 31), date(2025, 2, 28), "30/360") == pytest.approx(28 / 360)
    assert yf(date(2025, 1, 30), date(2025, 3, 31), "30/360") == pytest.approx(60 / 360)


def test_act_365f():
    assert yf(date(2025, 1, 1), date(2026, 1, 1), "ACT/365F") == 1.0


def test_act_act_full_period_is_exact():
    assert yf(date(2025, 1, 15), date(2025, 7, 15), "ACT/ACT") == 0.5


def test_month_end_rule():
    ends = [p.end for p in schedule(date(2026, 1, 10), date(2028, 2, 29), 2)]
    assert ends == [date(2026, 2, 28), date(2026, 8, 31), date(2027, 2, 28),
                    date(2027, 8, 31), date(2028, 2, 29)]


def test_no_day_drift_through_february():
    ends = [p.end for p in schedule(date(2025, 8, 30), date(2027, 8, 30), 2)]
    assert ends == [date(2026, 2, 28), date(2026, 8, 30),
                    date(2027, 2, 28), date(2027, 8, 30)]


def test_front_stub_and_contiguity():
    periods = schedule(date(2025, 3, 1), date(2027, 1, 15), 2)
    assert periods[0].start == date(2025, 3, 1)
    assert periods[0].ref_start == date(2025, 1, 15)
    assert all(a.end == b.start for a, b in zip(periods, periods[1:]))


@pytest.mark.parametrize("issue,maturity,frequency", [
    (date(2025, 1, 1), date(2025, 1, 1), 2),
    (date(2025, 1, 1), date(2027, 1, 1), 3),
])
def test_invalid_schedule(issue, maturity, frequency):
    with pytest.raises(ValueError):
        schedule(issue, maturity, frequency)
