"""
egx_calendar.py — Egyptian Exchange (EGX) trading calendar, Phase E.

Pure module: no Streamlit, no network, no I/O. It replaces the weekend-only
helper in common.py (Sun-Thu, no holidays, start day included) with a
holiday-aware calendar whose range function excludes the start day.

Trading week
------------
EGX trades Sunday-Thursday; Friday and Saturday are the weekend.

Trading days per year
---------------------
TRADING_DAYS_YEAR = 242. Evidence: COMI Yahoo daily rows per calendar year
2020-2025 were 243, 244, 244, 242, 240, 242 (mean 242.2). Use 242, not the
US-market 252, when annualising EGX daily volatility / drift. (Callers still
using 252 are a Phase E follow-up; this module only supplies the constant.)

Holiday table, 2024-2027
------------------------
EGX_HOLIDAYS maps datetime.date -> holiday name and holds *closure* days:
the day the exchange is actually shut, which is what a trading calendar
needs. Two consequences:

* The Egyptian government often moves the observed day of a fixed-date
  holiday to the following Thursday. For 2026 the researched closure dates
  are used INSTEAD of the nominal dates where they differ (e.g. 25 Jan
  observed Thu 29 Jan, Labour Day observed Thu 7 May, 30 Jun observed
  Thu 2 Jul, Armed Forces Day observed Thu 8 Oct), so the nominal date is
  a trading day in 2026 if it falls Sun-Thu. Sources for the 2026 closures
  (EGX Trading Calendar 2026), accessed Dec 2026:
      https://marketsessiontimes.com/guides/egypt-stock-market-holidays/
      https://tradingcalendars.com/calendars/XCAI.TRADE
  Lunar (Hijri) dates in that list are liable to change by a day depending
  on moon sighting and the official announcement.

* For 2024, 2025 and 2027 the fixed-date holidays (1 Jan New Year (bank
  holiday), 7 Jan Coptic Christmas, 25 Jan Revolution / Police Day,
  25 Apr Sinai Liberation Day, 1 May Labour Day, 30 Jun, 23 Jul Revolution
  Day, 6 Oct Armed Forces Day) are entered on their nominal dates, even
  when they fall on Fri/Sat (weekend anyway). Observed-Thursday moves for
  those years are NOT modelled: they are announced year by year and are
  not predictable from the nominal date. Movable feasts (Eid al-Fitr,
  Eid al-Adha / Arafat, Islamic New Year, Prophet's Birthday, Coptic
  Easter, Sham El Nessim) are entered on their announced dates for
  2024/2025 and on estimated dates for 2027; estimated entries are also
  collected in ESTIMATED_HOLIDAYS and carry "(estimated)" in their name.
  The 2024 Eid al-Fitr span includes 9 and 12 Apr as estimated extra
  closure days around Eid itself (10 Apr).

Verify this table against the official EGX holiday announcement every
year before relying on it for a live forecast; treat 2027 movable dates
and any observed-Thursday shift as provisional until announced. Outside
2024-2027 only the Sun-Thu weekend rule applies (see calendar_coverage).
"""

from __future__ import annotations

import datetime as _dt

import pandas as pd

__all__ = [
    "TRADING_DAYS_YEAR",
    "EGX_HOLIDAYS",
    "ESTIMATED_HOLIDAYS",
    "HOLIDAY_YEARS",
    "is_egx_trading_day",
    "next_egx_trading_day",
    "egx_bdate_range",
    "egx_trading_days_between",
    "calendar_coverage",
    "trading_days_in_year",
]

# COMI Yahoo rows 2020-2025: 243, 244, 244, 242, 240, 242 -> mean 242.2.
TRADING_DAYS_YEAR = 242

HOLIDAY_YEARS = (2024, 2027)  # inclusive coverage of EGX_HOLIDAYS

_d = _dt.date

# (date, name, estimated?) — closure days, see module docstring.
_HOLIDAY_ROWS = [
    # ── 2024 ──────────────────────────────────────────────────────────
    (_d(2024, 1, 1), "New Year's Day (bank holiday)", False),
    (_d(2024, 1, 7), "Coptic Christmas", False),
    (_d(2024, 1, 25), "Revolution Day / Police Day", False),
    (_d(2024, 4, 9), "Eid al-Fitr holiday (estimated)", True),
    (_d(2024, 4, 10), "Eid al-Fitr", False),
    (_d(2024, 4, 11), "Eid al-Fitr holiday", False),
    (_d(2024, 4, 12), "Eid al-Fitr holiday (estimated)", True),
    (_d(2024, 4, 25), "Sinai Liberation Day", False),
    (_d(2024, 5, 1), "Labour Day", False),
    (_d(2024, 5, 5), "Coptic Easter", False),
    (_d(2024, 5, 6), "Sham El Nessim", False),
    (_d(2024, 6, 15), "Arafat Day", False),
    (_d(2024, 6, 16), "Eid al-Adha", False),
    (_d(2024, 6, 17), "Eid al-Adha holiday", False),
    (_d(2024, 6, 18), "Eid al-Adha holiday", False),
    (_d(2024, 6, 30), "30 June Revolution Day", False),
    (_d(2024, 7, 7), "Islamic New Year", False),
    (_d(2024, 7, 23), "23 July Revolution Day", False),
    (_d(2024, 9, 15), "Prophet's Birthday", False),
    (_d(2024, 10, 6), "Armed Forces Day", False),
    # ── 2025 ──────────────────────────────────────────────────────────
    (_d(2025, 1, 1), "New Year's Day (bank holiday)", False),
    (_d(2025, 1, 7), "Coptic Christmas", False),
    (_d(2025, 1, 25), "Revolution Day / Police Day", False),
    (_d(2025, 3, 30), "Eid al-Fitr", False),
    (_d(2025, 3, 31), "Eid al-Fitr holiday", False),
    (_d(2025, 4, 1), "Eid al-Fitr holiday", False),
    (_d(2025, 4, 20), "Coptic Easter", False),
    (_d(2025, 4, 21), "Sham El Nessim", False),
    (_d(2025, 4, 25), "Sinai Liberation Day", False),
    (_d(2025, 5, 1), "Labour Day", False),
    (_d(2025, 6, 5), "Arafat Day", False),
    (_d(2025, 6, 6), "Eid al-Adha", False),
    (_d(2025, 6, 7), "Eid al-Adha holiday", False),
    (_d(2025, 6, 8), "Eid al-Adha holiday", False),
    (_d(2025, 6, 9), "Eid al-Adha holiday", False),
    (_d(2025, 6, 26), "Islamic New Year", False),
    (_d(2025, 6, 30), "30 June Revolution Day", False),
    (_d(2025, 7, 23), "23 July Revolution Day", False),
    (_d(2025, 9, 4), "Prophet's Birthday", False),
    (_d(2025, 10, 6), "Armed Forces Day", False),
    # ── 2026: researched EGX closure dates (observed-Thursday moves
    #    already applied; nominal dates that were moved are trading days).
    (_d(2026, 1, 1), "New Year's Day (bank holiday)", False),
    (_d(2026, 1, 7), "Coptic Christmas", False),
    (_d(2026, 1, 29), "Revolution Day / Police Day (observed)", False),
    (_d(2026, 3, 19), "Eid al-Fitr holiday", False),
    (_d(2026, 3, 22), "Eid al-Fitr holiday", False),
    (_d(2026, 3, 23), "Eid al-Fitr holiday", False),
    (_d(2026, 4, 12), "Coptic Easter", False),
    (_d(2026, 4, 13), "Sham El Nessim", False),
    (_d(2026, 5, 7), "Labour Day (observed)", False),
    (_d(2026, 5, 26), "Arafat Day / Eid al-Adha holiday", False),
    (_d(2026, 5, 27), "Eid al-Adha holiday", False),
    (_d(2026, 5, 28), "Eid al-Adha holiday", False),
    (_d(2026, 5, 31), "Eid al-Adha holiday", False),
    (_d(2026, 6, 18), "Islamic New Year (observed)", False),
    (_d(2026, 7, 2), "30 June Revolution Day (observed)", False),
    (_d(2026, 7, 23), "23 July Revolution Day", False),
    (_d(2026, 8, 27), "Prophet's Birthday (observed)", False),
    (_d(2026, 10, 8), "Armed Forces Day (observed)", False),
    # ── 2027: fixed dates nominal; movable feasts estimated ──────────
    (_d(2027, 1, 1), "New Year's Day (bank holiday)", False),
    (_d(2027, 1, 7), "Coptic Christmas", False),
    (_d(2027, 1, 25), "Revolution Day / Police Day", False),
    (_d(2027, 3, 9), "Eid al-Fitr holiday (estimated)", True),
    (_d(2027, 3, 10), "Eid al-Fitr (estimated)", True),
    (_d(2027, 3, 11), "Eid al-Fitr holiday (estimated)", True),
    (_d(2027, 4, 25), "Sinai Liberation Day", False),
    (_d(2027, 5, 1), "Labour Day", False),
    (_d(2027, 5, 2), "Coptic Easter (estimated)", True),
    (_d(2027, 5, 3), "Sham El Nessim (estimated)", True),
    (_d(2027, 5, 15), "Arafat Day (estimated)", True),
    (_d(2027, 5, 16), "Eid al-Adha (estimated)", True),
    (_d(2027, 5, 17), "Eid al-Adha holiday (estimated)", True),
    (_d(2027, 5, 18), "Eid al-Adha holiday (estimated)", True),
    (_d(2027, 5, 19), "Eid al-Adha holiday (estimated)", True),
    (_d(2027, 6, 6), "Islamic New Year (estimated)", True),
    (_d(2027, 6, 30), "30 June Revolution Day", False),
    (_d(2027, 7, 23), "23 July Revolution Day", False),
    (_d(2027, 8, 15), "Prophet's Birthday (estimated)", True),
    (_d(2027, 10, 6), "Armed Forces Day", False),
]

EGX_HOLIDAYS: dict[_dt.date, str] = {d: name for d, name, _ in _HOLIDAY_ROWS}
ESTIMATED_HOLIDAYS: frozenset = frozenset(
    d for d, _, estimated in _HOLIDAY_ROWS if estimated
)

_ONE_DAY = _dt.timedelta(days=1)
# Python weekday(): Mon=0 ... Fri=4, Sat=5, Sun=6. EGX weekend is Fri/Sat.
_WEEKEND = (4, 5)


def _as_date(value) -> _dt.date:
    """Coerce date / datetime / pd.Timestamp / 'YYYY-MM-DD' to datetime.date."""
    if isinstance(value, _dt.datetime):  # also covers pd.Timestamp
        return value.date()
    if isinstance(value, _dt.date):
        return value
    return pd.Timestamp(value).date()


def is_egx_trading_day(day) -> bool:
    """True if `day` is an EGX trading day: Sun-Thu and not a holiday.

    Accepts datetime.date, datetime.datetime, pd.Timestamp or a date string.
    Outside 2024-2027 only the weekend rule is known (see calendar_coverage).
    """
    d = _as_date(day)
    return d.weekday() not in _WEEKEND and d not in EGX_HOLIDAYS


def next_egx_trading_day(day) -> _dt.date:
    """First EGX trading day strictly AFTER `day` (never `day` itself)."""
    d = _as_date(day) + _ONE_DAY
    while not is_egx_trading_day(d):
        d += _ONE_DAY
    return d


def egx_bdate_range(start, periods) -> pd.DatetimeIndex:
    """Next `periods` EGX trading days STRICTLY AFTER `start`.

    `start` is always excluded, even when it is itself a trading day: pass
    the last observed close date and the result is the forecast horizon.
    (The old common.py helper included `start`, so callers passed
    ``last_date + 1 day``; those callers must drop the ``+ 1`` when they
    switch to this function, or every forecast date shifts one trading
    day late.)

    periods=0 returns an empty DatetimeIndex; periods<0 raises ValueError.
    """
    periods = int(periods)
    if periods < 0:
        raise ValueError(f"periods must be >= 0, got {periods}")
    days = []
    d = _as_date(start)
    while len(days) < periods:
        d = next_egx_trading_day(d)
        days.append(pd.Timestamp(d))
    return pd.DatetimeIndex(days)


def egx_trading_days_between(start, end) -> int:
    """Number of EGX trading days in the half-open interval (start, end].

    `start` is excluded, `end` is included if it is a trading day.
    Returns 0 when end <= start.
    """
    d, last = _as_date(start), _as_date(end)
    count = 0
    while d < last:
        d += _ONE_DAY
        if is_egx_trading_day(d):
            count += 1
    return count


def calendar_coverage(day) -> str:
    """'' if `day`'s year has a holiday table, else a warning string.

    Use it to surface "holidays unknown for this year" in the UI instead of
    silently treating every Sun-Thu as a trading day.
    """
    year = _as_date(day).year
    lo, hi = HOLIDAY_YEARS
    if lo <= year <= hi:
        return ""
    return (
        f"EGX holiday table covers {lo}-{hi} only; {year} dates use the "
        f"Sunday-Thursday weekend rule with no holidays, so forecast dates "
        f"in {year} may fall on actual exchange holidays."
    )


def trading_days_in_year(year) -> int:
    """Count of EGX trading days in calendar `year` per this calendar.

    For years outside 2024-2027 this is the Sun-Thu count with no
    holidays deducted, so it overstates the true count.
    """
    year = int(year)
    return egx_trading_days_between(_d(year - 1, 12, 31), _d(year, 12, 31))
