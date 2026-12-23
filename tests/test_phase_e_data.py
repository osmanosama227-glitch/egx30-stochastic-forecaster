"""Phase E piece B tests: data layer in common.py (cleaning, inclusive-end
loading, ticker probe, validation flags, quality summary, banner) and
the single TRADING_DAYS_YEAR annualisation constant.

No network: yfinance is monkeypatched everywhere it is used.
"""

import inspect
import pathlib

import numpy as np
import pandas as pd
import pytest

import common as c
import diagnostics
import egx_calendar
import metrics
import stress_engine

WORK = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clear_caches():
    c._load_data_cached.clear()
    c._probe_working_tickers.clear()
    yield
    c._load_data_cached.clear()
    c._probe_working_tickers.clear()


def _yf_frame(ticker, dates, closes, volumes=None):
    """Frame shaped like yf.download(single ticker): MultiIndex
    (Price, Ticker) columns."""
    volumes = volumes if volumes is not None else [1000] * len(dates)
    cols = pd.MultiIndex.from_tuples(
        [("Close", ticker), ("Volume", ticker)], names=["Price", "Ticker"])
    return pd.DataFrame(
        np.column_stack([closes, volumes]).astype(float),
        index=pd.DatetimeIndex(dates), columns=cols)


# ─────────────────────────────────────────────
# clean_price_data
# ─────────────────────────────────────────────
def test_clean_dup_unsorted_tz_invalid_and_volume():
    idx = pd.DatetimeIndex([
        "2024-01-03 15:00", "2024-01-01 15:00", "2024-01-02 15:00",
        "2024-01-02 16:00",  # duplicate date, later print wins
        "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07",
        "2024-01-08",
    ]).tz_localize("Africa/Cairo")
    df = pd.DataFrame({
        "Close": [30.0, 10.0, 20.0, 21.0, np.nan, np.inf, -5.0, 0.0, 40.0],
        "Volume": [300, 100, 200, 210, 1, 1, 1, 1, -9],
    }, index=idx)
    close, volume, rep = c.clean_price_data(df)
    assert rep["error"] is None
    assert list(close.index) == list(pd.to_datetime(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-08"]))
    assert close.index.tz is None
    assert close.tolist() == [10.0, 21.0, 30.0, 40.0]  # dup kept LAST
    assert rep["dropped_dup"] == 1
    assert rep["dropped_nan"] == 1
    assert rep["dropped_inf"] == 1
    assert rep["dropped_nonpositive"] == 2  # -5 and 0
    assert rep["dropped_invalid"] == 4
    assert rep["n_input"] == 9 and rep["n_output"] == 4
    # Volume aligned to surviving dates; negative volume -> NaN, row kept.
    assert volume.iloc[:3].tolist() == [100.0, 210.0, 300.0]
    assert np.isnan(volume.iloc[3])
    assert rep["volume_available"] is True


def test_clean_series_input_no_volume():
    s = pd.Series([5.0, 6.0], index=pd.to_datetime(["2024-01-02", "2024-01-01"]))
    close, volume, rep = c.clean_price_data(s)
    assert close.tolist() == [6.0, 5.0]  # sorted
    assert volume is None and rep["volume_available"] is False


def test_clean_empty_none_and_missing_close():
    for bad in (None, pd.DataFrame(), pd.Series(dtype=float)):
        close, volume, rep = c.clean_price_data(bad)
        assert len(close) == 0 and volume is None and rep["error"]
    df = pd.DataFrame({"Open": [1.0], "High": [2.0]},
                      index=pd.to_datetime(["2024-01-01"]))
    close, volume, rep = c.clean_price_data(df)
    assert len(close) == 0 and "Close" in rep["error"]


def test_clean_multiindex_two_tickers_never_guesses():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    cols = pd.MultiIndex.from_tuples(
        [("Close", "COMI.CA"), ("Volume", "COMI.CA"),
         ("Close", "TMGH.CA"), ("Volume", "TMGH.CA")],
        names=["Price", "Ticker"])
    df = pd.DataFrame([[10, 1, 99, 2], [11, 1, 98, 2], [12, 1, 97, 2]],
                      index=dates, columns=cols, dtype=float)
    # No ticker given + several present: error, not iloc[:, 0].
    close, volume, rep = c.clean_price_data(df)
    assert len(close) == 0 and "multiple tickers" in rep["error"]
    # Explicit ticker selects THAT ticker (TMGH is not the first column).
    close, volume, rep = c.clean_price_data(df, ticker="TMGH.CA")
    assert rep["error"] is None and close.tolist() == [99.0, 98.0, 97.0]
    assert volume.tolist() == [2.0, 2.0, 2.0]
    # Unknown ticker is an error too.
    close, _, rep = c.clean_price_data(df, ticker="XXXX.CA")
    assert len(close) == 0 and rep["error"]


def test_clean_multiindex_group_by_ticker_orientation():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    cols = pd.MultiIndex.from_tuples(
        [("COMI.CA", "Close"), ("COMI.CA", "Volume")],
        names=["Ticker", "Price"])
    df = pd.DataFrame([[10, 5], [11, 6]], index=dates, columns=cols, dtype=float)
    close, volume, rep = c.clean_price_data(df, ticker="COMI.CA")
    assert rep["error"] is None and close.tolist() == [10.0, 11.0]
    assert volume.tolist() == [5.0, 6.0]


# ─────────────────────────────────────────────
# load_data_with_metadata / load_data
# ─────────────────────────────────────────────
def test_load_end_is_inclusive_not_plus_seven(monkeypatch):
    calls = {}

    def fake_download(ticker, **kwargs):
        calls.update(kwargs)
        # Yahoo would return bars up to the exclusive end; include one
        # row past the requested end to prove clipping.
        return _yf_frame(ticker,
                         ["2024-03-01", "2024-03-04", "2024-03-05", "2024-03-06"],
                         [10.0, 11.0, 12.0, 13.0])

    monkeypatch.setattr(c.yf, "download", fake_download)
    close, meta = c.load_data_with_metadata("COMI.CA", "2024-03-01", "2024-03-05")
    assert calls["start"] == "2024-03-01"
    assert calls["end"] == "2024-03-06"  # end + 1 day (exclusive), never +7
    assert calls["auto_adjust"] is True
    assert close.index[-1] == pd.Timestamp("2024-03-05")  # inclusive bar kept
    assert 13.0 not in close.tolist()  # past-end row clipped
    assert meta["error"] is None
    assert meta["source"] == "Yahoo Finance" and meta["adjusted"] is True
    assert meta["ticker"] == "COMI.CA"
    assert meta["requested_start"] == "2024-03-01"
    assert meta["requested_end"] == "2024-03-05"
    assert meta["download_end_exclusive"] == "2024-03-06"
    assert meta["n_obs"] == 3 and meta["n_clipped_outside_window"] == 1
    assert meta["cleaning_report"]["n_output"] == 4
    assert meta["volume"] is not None and len(meta["volume"]) == 3
    assert "survivorship" in meta["survivorship_note"].lower()
    assert meta["quality"]["n_obs"] == 3
    assert meta["quality_as_of"] == "2024-03-05"  # historical: vs window end


def test_load_live_caps_end_at_cairo_today(monkeypatch):
    calls = {}

    def fake_download(ticker, **kwargs):
        calls.update(kwargs)
        today = c._cairo_today()
        return _yf_frame(ticker, [today - pd.Timedelta(days=1), today],
                         [10.0, 11.0])

    monkeypatch.setattr(c.yf, "download", fake_download)
    close, meta = c.load_data_with_metadata(
        "COMI.CA", "2020-01-01", "2099-01-01", live=True)
    today_iso = c._cairo_today().date().isoformat()
    assert meta["requested_end"] == today_iso
    assert meta["original_requested_end"] == "2099-01-01"
    assert meta["end_capped"] is True
    expected_exclusive = (c._cairo_today() + pd.Timedelta(days=1)).date().isoformat()
    assert calls["end"] == expected_exclusive
    assert meta["quality_as_of"] == today_iso


def test_load_failure_and_empty_return_metadata_error(monkeypatch):
    def boom(ticker, **kwargs):
        raise ConnectionError("feed down")

    monkeypatch.setattr(c.yf, "download", boom)
    close, meta = c.load_data_with_metadata("COMI.CA", "2024-01-01", "2024-02-01")
    assert len(close) == 0
    assert "feed down" in meta["error"]
    assert meta["source"] == "Yahoo Finance" and meta["adjusted"] is True
    assert meta["n_obs"] == 0 and meta["volume"] is None

    monkeypatch.setattr(c.yf, "download", lambda ticker, **kw: pd.DataFrame())
    close, meta = c.load_data_with_metadata("TMGH.CA", "2024-01-01", "2024-02-01")
    assert len(close) == 0 and "no rows" in meta["error"]


def test_load_data_compat_attrs_and_cache(monkeypatch):
    import streamlit as st

    calls = {"n": 0}

    def fake_download(ticker, **kwargs):
        calls["n"] += 1
        return _yf_frame(ticker, ["2024-03-01", "2024-03-04"], [10.0, 11.0])

    monkeypatch.setattr(c.yf, "download", fake_download)
    s1 = c.load_data("COMI.CA", "2024-03-01", "2024-03-04")
    s2 = c.load_data("COMI.CA", "2024-03-01", "2024-03-04")
    assert calls["n"] == 1  # ttl cache still works
    assert s1.tolist() == [10.0, 11.0]
    assert s1.attrs["metadata"]["source"] == "Yahoo Finance"
    assert s1.attrs["metadata"]["adjusted"] is True

    # attrs must not break st.cache_data hashing of the series.
    @st.cache_data(show_spinner=False)
    def _cached_len(series):
        return len(series)

    assert _cached_len(s1) == 2
    assert _cached_len(s2) == 2
    _cached_len.clear()


# ─────────────────────────────────────────────
# get_working_tickers
# ─────────────────────────────────────────────
def test_working_tickers_all_fail_is_empty_not_all(monkeypatch):
    def boom(*args, **kwargs):
        raise ConnectionError("feed down")

    monkeypatch.setattr(c.yf, "download", boom)
    working, status = c.get_working_tickers_status()
    assert working == []
    assert "No EGX30 tickers" in status
    assert c.get_working_tickers() == []  # compat wrapper, cached probe


def test_working_tickers_partial_from_bulk_download(monkeypatch):
    dates = pd.bdate_range("2024-01-01", periods=8)
    cols = pd.MultiIndex.from_tuples(
        [("COMI.CA", "Close"), ("COMI.CA", "Volume"),
         ("TMGH.CA", "Close"), ("TMGH.CA", "Volume")],
        names=["Ticker", "Price"])
    frame = pd.DataFrame(
        np.column_stack([np.linspace(10, 11, 8), np.full(8, 100.0),
                         np.full(8, np.nan), np.full(8, np.nan)]),
        index=dates, columns=cols)

    def fake_download(tickers, **kwargs):
        assert kwargs.get("group_by") == "ticker"
        return frame

    monkeypatch.setattr(c.yf, "download", fake_download)
    working, status = c.get_working_tickers_status()
    assert working == ["COMI.CA"]  # TMGH all-NaN, rest absent
    assert "1/25" in status and "TMGH.CA" in status


# ─────────────────────────────────────────────
# validate_price_data flags
# ─────────────────────────────────────────────
def test_validate_flags_jump_and_zero_returns():
    dates = pd.bdate_range("2024-01-01", periods=80)
    prices = pd.Series(100.0, index=dates)  # all zero returns...
    prices.iloc[-1] = 100.0 * np.exp(0.5)   # ...then a +65% jump
    ok, errors, warnings_ = c.validate_price_data(
        prices, as_of=dates[-1])
    assert ok and not errors
    joined = " ".join(warnings_)
    assert "flagged jump" in joined
    assert "zero return" in joined
    assert len(prices) == 80  # flagged, not deleted


def test_validate_flags_robust_sigma_jump_below_035():
    rng = np.random.RandomState(0)
    lr = rng.normal(0, 0.001, 120)  # calm 0.1%/day series
    lr[-1] = 0.05                   # +5%: <0.35 but >>8 robust sigmas
    dates = pd.bdate_range("2024-01-01", periods=121)
    prices = pd.Series(100.0 * np.exp(np.concatenate([[0.0], np.cumsum(lr)])),
                       index=dates)
    ok, _, warnings_ = c.validate_price_data(prices, as_of=dates[-1])
    assert ok
    assert any("flagged jump" in w for w in warnings_)


def test_validate_stale_in_trading_days():
    dates = c.egx_bdate_range("2024-01-01", 70)
    prices = pd.Series(np.linspace(100, 110, 70), index=dates)
    fresh_as_of = c.egx_bdate_range(dates[-1], 2)[-1]
    _, _, warnings_ = c.validate_price_data(prices, as_of=fresh_as_of)
    assert not any("STALE" in w for w in warnings_)
    stale_as_of = c.egx_bdate_range(dates[-1], 6)[-1]
    _, _, warnings_ = c.validate_price_data(prices, as_of=stale_as_of)
    assert any("STALE DATA" in w and "6 EGX trading days" in w
               for w in warnings_)


# ─────────────────────────────────────────────
# data_quality_summary / render_data_banner
# ─────────────────────────────────────────────
def test_data_quality_summary_stale_zero_jumps_gaps():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03",
                            "2024-01-04", "2024-02-01"])  # >10d gap before last
    prices = pd.Series([100.0, 100.0, 100.0, 100.0 * np.exp(0.5),
                        100.0 * np.exp(0.5)], index=dates)
    volume = pd.Series([0.0, 0.0, 10.0, 10.0, 10.0], index=dates)
    as_of = c.egx_bdate_range(dates[-1], 5)[-1]
    q = c.data_quality_summary(prices, volume=volume, as_of=as_of)
    assert q["source"] == "Yahoo Finance" and q["adjusted"] is True
    assert q["first_date"] == "2024-01-01" and q["last_date"] == "2024-02-01"
    assert q["n_obs"] == 5
    assert q["last_close_age_trading_days"] == 5 and q["stale"] is True
    assert q["pct_zero_return"] == pytest.approx(75.0)  # 3 of 4 returns
    assert q["pct_zero_volume"] == pytest.approx(40.0)
    assert q["flagged_jumps"] == 1
    assert q["flagged_jump_dates"] == ["2024-01-04"]
    assert q["big_gaps"] == 1
    assert "survivorship" in q["survivorship_note"].lower()
    assert "price limit" in q["price_limit_note"].lower()
    # No volume -> pct_zero_volume is None, not 0.
    assert c.data_quality_summary(prices, as_of=as_of)["pct_zero_volume"] is None
    # Empty input: same keys, no crash.
    q0 = c.data_quality_summary(pd.Series(dtype=float))
    assert q0["n_obs"] == 0 and q0["last_date"] is None and q0["stale"] is False


class _FakeSt:
    def __init__(self):
        self.captions, self.warnings, self.errors = [], [], []

    def caption(self, msg):
        self.captions.append(str(msg))

    def warning(self, msg):
        self.warnings.append(str(msg))

    def error(self, msg):
        self.errors.append(str(msg))


def test_render_data_banner_stale_and_empty(monkeypatch):
    fake = _FakeSt()
    monkeypatch.setattr(c, "st", fake)
    dates = c.egx_bdate_range("2024-01-01", 30)
    prices = pd.Series(np.linspace(100, 105, 30), index=dates)
    meta = {"source": "Yahoo Finance", "adjusted": True,
            "quality_as_of": c.egx_bdate_range(dates[-1], 6)[-1].date().isoformat()}
    q = c.render_data_banner(prices, "COMI.CA", metadata=meta)
    assert q["stale"] is True
    assert any("STALE DATA" in w for w in fake.warnings)
    assert any("adjusted close" in cap and "30 observations" in cap
               for cap in fake.captions)
    assert any("survivorship" in cap.lower() for cap in fake.captions)
    assert any("price limit" in cap.lower() for cap in fake.captions)

    fake2 = _FakeSt()
    monkeypatch.setattr(c, "st", fake2)
    q = c.render_data_banner(pd.Series(dtype=float), "COMI.CA")
    assert q["n_obs"] == 0
    assert any("No price data" in e for e in fake2.errors)


# ─────────────────────────────────────────────
# Annualisation constant + re-exports
# ─────────────────────────────────────────────
def test_trading_days_year_single_constant():
    assert egx_calendar.TRADING_DAYS_YEAR == 242
    assert c.TRADING_DAYS_YEAR == 242
    assert diagnostics.TRADING_DAYS_YEAR == 242
    assert stress_engine.TRADING_DAYS_YEAR == 242
    # No sqrt(252) annualisation left in the modules this piece owns.
    # (Remaining literal 252s are the 252-day lookback window and the
    # Heston kappa=3/252 daily-rate convention — see common.py comments.)
    for name in ("common.py", "diagnostics.py", "stress_engine.py",
                 "backtest.py", "conformal.py"):
        text = (WORK / name).read_text(encoding="utf-8")  # Windows default cp1252 chokes on emoji/— in sources
        assert "sqrt(252)" not in text, name
        assert "sqrt(252.0)" not in text, name
    assert "TRADING_DAYS_YEAR" in inspect.getsource(c.calibrate_drift)


def test_diagnostics_ann_vol_uses_242():
    rng = np.random.RandomState(3)
    lr = rng.normal(0.0005, 0.02, 300)
    dates = pd.bdate_range("2024-01-01", periods=301)
    prices = pd.Series(100.0 * np.exp(np.concatenate([[0.0], np.cumsum(lr)])),
                       index=dates)
    diag = diagnostics.HistoricalDiagnostics.from_prices(prices)
    expected = float(pd.Series(lr).std() * np.sqrt(242))
    assert diag.ann_volatility == pytest.approx(expected, rel=1e-9)


def test_stress_sigma_daily_uses_242():
    class _Diag:
        ann_volatility = 0.242

    cfg, _note = stress_engine._generic_shock_config(_Diag(), horizon=10)
    expected = -2.5 * (0.242 / np.sqrt(242)) * np.sqrt(10)
    assert cfg["magnitude"] == pytest.approx(expected, rel=1e-12)


def test_reexports_are_the_real_functions():
    assert c.egx_bdate_range is egx_calendar.egx_bdate_range
    assert c.signal_label is metrics.signal_label
    # Strictly-after semantics: start itself is excluded.
    rng = c.egx_bdate_range("2024-01-01", 3)  # a Monday, trading day
    assert pd.Timestamp("2024-01-01") not in rng
    assert len(rng) == 3


def test_signal_label_descriptive_no_advice_words():
    for ret in (-30, -5, 0, 5, 15, 40):
        for prob in (0.1, 0.35, 0.5, 0.8):
            label, cls = c.signal_label(ret, prob)
            for word in ("BUY", "SELL", "HOLD"):
                assert word not in label.upper()
            assert cls in ("pos", "neu", "neg")
    # horizon_days kwarg is accepted (pages may pass the real horizon).
    label, _ = c.signal_label(10, 0.3, horizon_days=30)
    assert label
