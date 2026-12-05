"""Day-count fractions and coupon schedules.

Simplification: weekends and holidays do not adjust payment dates.
"""
import calendar
from dataclasses import dataclass
from datetime import date

from dateutil.relativedelta import relativedelta

DAY_COUNTS = ("30/360", "ACT/365F", "ACT/ACT")
FREQUENCIES = (1, 2, 4, 12)


@dataclass(frozen=True)
class Period:
    start: date      # accrual start (the issue date for a front stub)
    end: date        # accrual end and payment date
    ref_start: date  # start of the regular (quasi) period, used by ACT/ACT


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def year_fraction(start: date, end: date, convention: str,
                  ref_start: date, ref_end: date, frequency: int) -> float:
    """Accrual fraction between start and end, inside one coupon period."""
    if convention == "ACT/365F":
        return (end - start).days / 365.0
    if convention == "ACT/ACT":  # ICMA
        return (end - start).days / ((ref_end - ref_start).days * frequency)
    if convention == "30/360":  # US bond basis
        d1 = min(start.day, 30)
        d2 = 30 if end.day == 31 and d1 == 30 else end.day
        days = (360 * (end.year - start.year)
                + 30 * (end.month - start.month) + (d2 - d1))
        return days / 360.0
    raise ValueError(f"unknown day count: {convention}")


def schedule(issue: date, maturity: date, frequency: int) -> tuple[Period, ...]:
    """Coupon periods rolled backwards from maturity (short front stub).

    Each date is offset from maturity directly, so month lengths never cause
    drift. A month-end maturity keeps every coupon on a month end.
    """
    if frequency not in FREQUENCIES:
        raise ValueError(f"unsupported frequency: {frequency}")
    if issue >= maturity:
        raise ValueError("issue must be before maturity")
    step = 12 // frequency
    end_of_month = is_month_end(maturity)

    dates = [maturity]
    k = 1
    while dates[-1] > issue:
        d = maturity - relativedelta(months=step * k)
        if end_of_month:
            d += relativedelta(day=31)
        dates.append(d)
        k += 1
    dates.reverse()

    return tuple(Period(max(q0, issue), q1, q0)
                 for q0, q1 in zip(dates, dates[1:]))
