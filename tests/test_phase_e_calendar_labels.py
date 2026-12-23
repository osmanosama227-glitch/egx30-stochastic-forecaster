"""
Phase E piece A: EGX holiday calendar (egx_calendar.py) and descriptive
risk metrics / labels (metrics.py).

Deterministic, offline. Dates below are checked against the 2026 EGX
closure list in egx_calendar's docstring (observed-Thursday moves applied).
"""

import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from egx_calendar import (
    EGX_HOLIDAYS,
    ESTIMATED_HOLIDAYS,
    TRADING_DAYS_YEAR,
    calendar_coverage,
    egx_bdate_range,
    egx_trading_days_between,
    is_egx_trading_day,
    next_egx_trading_day,
    trading_days_in_year,
)
from metrics import (
    cairo_now,
    historical_var_cvar,
    signal_label,
    signal_thresholds_text,
)

D = date


# ── Calendar: weekend and holidays ────────────────────────────────────

def test_trading_days_year_is_242():
    # COMI Yahoo rows 2020-2025: 243, 244, 244, 242, 240, 242 (mean 242.2).
    assert TRADING_DAYS_YEAR == 242


def test_weekend_is_friday_saturday():
    assert not is_egx_trading_day(D(2026, 1, 2))    # Friday
    assert not is_egx_trading_day(D(2026, 1, 3))    # Saturday
    assert is_egx_trading_day(D(2026, 1, 4))        # Sunday
    assert is_egx_trading_day(D(2026, 1, 8))        # Thursday


def test_fixed_holidays_2026():
    assert not is_egx_trading_day(D(2026, 1, 1))    # New Year (bank)
    assert not is_egx_trading_day(D(2026, 1, 7))    # Coptic Christmas
    assert not is_egx_trading_day(D(2026, 7, 23))   # 23 July Revolution


def test_2026_observed_thursday_closures_replace_nominal_dates():
    # Nominal date trades (if Sun-Thu); the observed Thursday is shut.
    assert is_egx_trading_day(D(2026, 1, 25))       # Sun, nominal 25 Jan
    assert not is_egx_trading_day(D(2026, 1, 29))   # observed closure
    assert not is_egx_trading_day(D(2026, 5, 7))    # Labour Day observed
    assert is_egx_trading_day(D(2026, 6, 30))       # Tue, nominal 30 Jun
    assert not is_egx_trading_day(D(2026, 7, 2))    # observed closure
    assert is_egx_trading_day(D(2026, 10, 6))       # Tue, nominal 6 Oct
    assert not is_egx_trading_day(D(2026, 10, 8))   # observed closure
    assert not is_egx_trading_day(D(2026, 6, 18))   # Islamic New Year obs.
    assert not is_egx_trading_day(D(2026, 8, 27))   # Prophet's Birthday obs.


def test_eid_closures_2026():
    # Eid al-Fitr: Thu 19 Mar, then Sun 22 / Mon 23 Mar (Fri/Sat between).
    assert not is_egx_trading_day(D(2026, 3, 19))
    assert not is_egx_trading_day(D(2026, 3, 22))
    assert not is_egx_trading_day(D(2026, 3, 23))
    assert is_egx_trading_day(D(2026, 3, 24))
    # Coptic Easter / Sham El Nessim.
    assert not is_egx_trading_day(D(2026, 4, 12))
    assert not is_egx_trading_day(D(2026, 4, 13))
    # Eid al-Adha / Arafat: Tue 26 - Thu 28 May, Sun 31 May.
    for day in (26, 27, 28, 31):
        assert not is_egx_trading_day(D(2026, 5, day))
    assert is_egx_trading_day(D(2026, 6, 1))


def test_holiday_table_shape():
    assert EGX_HOLIDAYS  # non-empty
    assert all(isinstance(d, date) for d in EGX_HOLIDAYS)
    assert all(2024 <= d.year <= 2027 for d in EGX_HOLIDAYS)
    assert all(name.strip() for name in EGX_HOLIDAYS.values())
    # Every year in coverage has a plausible number of closures.
    for year in (2024, 2025, 2026, 2027):
        n = sum(1 for d in EGX_HOLIDAYS if d.year == year)
        assert 15 <= n <= 25, (year, n)
    # Estimated entries are a labelled subset (2027 movable feasts etc.).
    assert ESTIMATED_HOLIDAYS <= set(EGX_HOLIDAYS)
    assert D(2027, 3, 10) in ESTIMATED_HOLIDAYS     # Eid al-Fitr 2027 est.
    assert all("estimated" in EGX_HOLIDAYS[d] for d in ESTIMATED_HOLIDAYS)
    assert D(2026, 3, 22) not in ESTIMATED_HOLIDAYS


def test_accepts_timestamp_datetime_and_string():
    assert is_egx_trading_day(pd.Timestamp("2026-01-08"))
    assert is_egx_trading_day(datetime(2026, 1, 8, 15, 30))
    assert not is_egx_trading_day("2026-01-07")


# ── Calendar: ranges ──────────────────────────────────────────────────

def test_bdate_range_excludes_start_even_if_trading_day():
    # Thu 8 Jan 2026 is a trading day; horizon starts Sun 11 Jan.
    got = egx_bdate_range(D(2026, 1, 8), 3)
    assert list(got) == list(pd.to_datetime(
        ["2026-01-11", "2026-01-12", "2026-01-13"]))


def test_bdate_range_skips_holidays_and_weekend():
    # From Wed 7 Jan (holiday): Thu 8, Sun 11, Mon 12.
    got = egx_bdate_range("2026-01-07", 3)
    assert list(got) == list(pd.to_datetime(
        ["2026-01-08", "2026-01-11", "2026-01-12"]))
    # Across Eid al-Fitr 2026: from Wed 18 Mar -> Tue 24, Wed 25 Mar.
    got = egx_bdate_range(D(2026, 3, 18), 2)
    assert list(got) == list(pd.to_datetime(["2026-03-24", "2026-03-25"]))


def test_bdate_range_year_boundary():
    # 31 Dec 2025 (Wed) -> 1 Jan holiday, Fri/Sat, then Sun 4 Jan 2026.
    got = egx_bdate_range(D(2025, 12, 31), 3)
    assert list(got) == list(pd.to_datetime(
        ["2026-01-04", "2026-01-05", "2026-01-06"]))
    # 31 Dec 2026 (Thu) -> Sun 3, Mon 4, Tue 5 Jan 2027 (7 Jan is holiday).
    got = egx_bdate_range(D(2026, 12, 31), 3)
    assert list(got) == list(pd.to_datetime(
        ["2027-01-03", "2027-01-04", "2027-01-05"]))


def test_bdate_range_zero_and_negative_periods():
    assert len(egx_bdate_range(D(2026, 1, 8), 0)) == 0
    with pytest.raises(ValueError):
        egx_bdate_range(D(2026, 1, 8), -1)


def test_next_trading_day_is_strictly_after():
    assert next_egx_trading_day(D(2026, 1, 8)) == D(2026, 1, 11)   # Thu->Sun
    assert next_egx_trading_day(D(2026, 1, 11)) == D(2026, 1, 12)  # not itself
    assert next_egx_trading_day(D(2026, 1, 6)) == D(2026, 1, 8)    # skips 7th


def test_trading_days_between_half_open():
    # (6 Jan, 11 Jan] 2026: Thu 8 and Sun 11 only (7th holiday, Fri/Sat).
    assert egx_trading_days_between(D(2026, 1, 6), D(2026, 1, 11)) == 2
    assert egx_trading_days_between(D(2026, 1, 11), D(2026, 1, 11)) == 0
    assert egx_trading_days_between(D(2026, 1, 11), D(2026, 1, 6)) == 0
    # Consistent with egx_bdate_range: n days out counts back to n.
    start = D(2026, 3, 16)
    horizon = egx_bdate_range(start, 10)
    assert egx_trading_days_between(start, horizon[-1].date()) == 10


def test_trading_days_in_year_plausible():
    for year in (2024, 2025, 2026, 2027):
        assert 235 <= trading_days_in_year(year) <= 250, year
    assert trading_days_in_year(2026) == 243


def test_calendar_coverage_warning():
    assert calendar_coverage(D(2026, 6, 1)) == ""
    assert calendar_coverage(D(2024, 1, 1)) == ""
    assert calendar_coverage(D(2027, 12, 31)) == ""
    for outside in (D(2023, 12, 31), D(2028, 1, 2)):
        warning = calendar_coverage(outside)
        assert warning and str(outside.year) in warning


# ── VaR / CVaR ────────────────────────────────────────────────────────

def _known_returns():
    # 100 returns: -0.200, -0.198, ..., -0.002 (step 0.002).
    # p5 rank = 0.05*99 = 4.95 -> -0.192 + 0.95*0.002 = -0.1901
    # p1 rank = 0.01*99 = 0.99 -> -0.200 + 0.99*0.002 = -0.19802
    return -0.20 + 0.002 * np.arange(100)


def test_var_cvar_known_values():
    out = historical_var_cvar(_known_returns())
    assert out["n"] == 100
    assert out["window_start"] is None and out["window_end"] is None
    assert out["p5_return"] == pytest.approx(-0.1901)
    assert out["var95_loss"] == pytest.approx(0.1901)   # positive loss
    # Tail at/below p5: -0.200..-0.192 (5 values), mean -0.196.
    assert out["cvar95_loss"] == pytest.approx(0.196)
    assert out["p1_return"] == pytest.approx(-0.19802)
    assert out["var99_loss"] == pytest.approx(0.19802)
    assert out["cvar99_loss"] == pytest.approx(0.200)   # only worst day
    assert out["cvar95_loss"] >= out["var95_loss"]
    assert out["var99_loss"] >= out["var95_loss"]


def test_var_cvar_series_window_and_nan_dropping():
    idx = pd.bdate_range("2025-01-01", periods=102)
    values = np.concatenate([_known_returns(), [np.nan, np.inf]])
    out = historical_var_cvar(pd.Series(values, index=idx))
    assert out["n"] == 100                      # NaN/inf dropped
    assert out["window_start"] == "2025-01-01"
    assert out["window_end"] == idx[99].strftime("%Y-%m-%d")
    assert out["var95_loss"] == pytest.approx(0.1901)


def test_var_cvar_empty_and_short_return_nan():
    for bad in ([], np.array([]), [0.01, -0.02, 0.005],
                pd.Series([], dtype=float)):
        out = historical_var_cvar(bad)
        assert out["n"] == len(bad)
        for key in ("p5_return", "var95_loss", "cvar95_loss",
                    "p1_return", "var99_loss", "cvar99_loss"):
            assert math.isnan(out[key]), key


def test_var_cvar_custom_level_and_validation():
    out = historical_var_cvar(_known_returns(), levels=(0.90,))
    assert out["p10_return"] == pytest.approx(-0.1802)
    assert out["var90_loss"] == pytest.approx(0.1802)
    assert "var95_loss" not in out
    with pytest.raises(ValueError):
        historical_var_cvar(_known_returns(), levels=(1.0,))
    with pytest.raises(ValueError):
        historical_var_cvar(_known_returns(), levels=(0.0,))


# ── Descriptive signal labels ─────────────────────────────────────────

def test_signal_label_branches():
    assert signal_label(25, 0.20) == ("Model mean well above last close", "pos")
    assert signal_label(12, 0.35) == ("Model mean above last close", "pos")
    assert signal_label(3, 0.45) == ("Model mean near/above last close", "neu")
    assert signal_label(-2, 0.45) == ("Model mean below last close", "neg")
    assert signal_label(0, 0.50) == ("Model mean below last close", "neg")
    assert signal_label(-2, 0.70) == (
        "Simulated paths mostly end below last close", "neg")


def test_signal_label_prob_loss_rule_wins_over_positive_mean():
    # Skewed simulation: positive mean, most paths still lose.
    label, css = signal_label(50, 0.61)
    assert label == "Simulated paths mostly end below last close"
    assert css == "neg"


def test_signal_label_boundaries_are_strict():
    # prob_loss == 0.60 is not "> 0.60"; ret == 20 is not "well above".
    assert signal_label(25, 0.60)[0] == "Model mean near/above last close"
    assert signal_label(20, 0.20)[0] == "Model mean above last close"
    assert signal_label(8, 0.30)[0] == "Model mean near/above last close"
    # prob_loss == 0.30 fails "well above" (< 0.30) but passes "above".
    assert signal_label(25, 0.30)[0] == "Model mean above last close"


def test_signal_labels_contain_no_trading_instruction():
    labels = set()
    for ret in (-30, -5, 0, 3, 12, 25, 60):
        for prob in (0.05, 0.25, 0.35, 0.45, 0.55, 0.70, 0.95):
            for horizon in (5, 10, 30, 60):
                labels.add(signal_label(ret, prob, horizon)[0])
    assert len(labels) >= 5
    for text in labels | {signal_thresholds_text(10),
                          signal_thresholds_text(30)}:
        for banned in ("BUY", "SELL", "HOLD"):
            assert banned not in text.upper(), (banned, text)


def test_signal_label_horizon_scaling():
    # 10-day cut-offs: 8% / 20%. At 40 days they double (sqrt(40/10)=2).
    assert signal_label(15, 0.35, horizon_days=10)[0] == \
        "Model mean above last close"
    assert signal_label(15, 0.35, horizon_days=40)[0] == \
        "Model mean near/above last close"
    assert signal_label(25, 0.25, horizon_days=10)[0] == \
        "Model mean well above last close"
    assert signal_label(25, 0.25, horizon_days=40)[0] == \
        "Model mean above last close"
    text40 = signal_thresholds_text(40)
    assert "40.0%" in text40 and "16.0%" in text40
    assert "descriptive, not a recommendation" in signal_thresholds_text(10)


def test_signal_label_input_validation():
    label, css = signal_label(float("nan"), 0.4)
    assert css == "neu" and "Insufficient data" in label
    with pytest.raises(ValueError):
        signal_label(10, 35)          # percent passed instead of fraction
    with pytest.raises(ValueError):
        signal_label(10, 0.4, horizon_days=0)


# ── Cairo time ────────────────────────────────────────────────────────

def test_cairo_now_is_timezone_aware_africa_cairo():
    now = cairo_now()
    assert now.tzinfo is not None
    assert str(now.tzinfo) == "Africa/Cairo"
    offset_hours = now.utcoffset().total_seconds() / 3600
    assert offset_hours in (2.0, 3.0)   # EET / EEST
    # Same instant as UTC now, within a few seconds.
    delta = abs((now - datetime.now(timezone.utc)).total_seconds())
    assert delta < 10
