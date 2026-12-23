"""
tests/test_phase_e_labels.py — Phase E honest-label / deployment checks.

Source-grep tests are deliberate here: the thing being pinned is the
wording a user reads on the pages and in the reports, which no numeric
test can see. Emoji page filenames are found via glob so the tests do
not depend on exact unicode names.
"""

import re
import tomllib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "pages").glob("*.py"))


def _read(path):
    return Path(path).read_text(encoding="utf-8")


def _page(prefix):
    matches = [p for p in PAGES if p.name.startswith(prefix)]
    assert len(matches) == 1, f"expected one page starting {prefix!r}, got {matches}"
    return _read(matches[0])


FORECAST = _page("1_")
ANALYSIS = _page("2_")
BACKTEST = _page("3_")
DIAGNOSTICS = _page("4_")
APP = _read(ROOT / "app.py")
REPORT = _read(ROOT / "report.py")
ALL_SOURCES = {
    "app.py": APP,
    "report.py": REPORT,
    **{p.name: _read(p) for p in PAGES},
}


def test_no_trading_action_labels_anywhere():
    # Word boundaries: DEFAULT_JUMP_Z_THRESHOLD must not trip the HOLD check.
    pattern = re.compile(r"\b(STRONG BUY|BUY|SELL|HOLD)\b")
    for name, src in ALL_SOURCES.items():
        assert not pattern.search(src), f"trading-action label found in {name}"


def test_no_win_loss_target_or_loss_floor_wording():
    banned = [
        r"win\s*/\s*loss",
        r"ensemble target",
        r"target egp",
        r"target price",
        r"loss floor",
    ]
    for name, src in ALL_SOURCES.items():
        for pat in banned:
            assert not re.search(pat, src, re.IGNORECASE), \
                f"{pat!r} found in {name}"


def test_honest_path_share_and_ensemble_mean_labels():
    for src in (FORECAST, REPORT):
        assert "Share of paths ending above / below last close" in src
        assert "Ensemble mean (simulated)" in src


def test_hero_subtitle_says_not_financial_advice():
    phrase = "Statistical / stochastic models — not financial advice"
    assert phrase in APP
    for name, src in ALL_SOURCES.items():
        if name == "report.py":
            continue  # report carries the same wording in its docstring, lower-case
        assert phrase in src, f"hero disclaimer missing in {name}"


def test_descriptive_label_with_thresholds_caption():
    assert "signal_label(exp_ret, prob_loss, horizon_days=forecast_days)" in FORECAST
    assert "signal_thresholds_text(forecast_days)" in FORECAST
    assert "signal_thresholds_text(forecast_days)" in REPORT
    assert "Descriptive label" in FORECAST
    assert "Descriptive label" in REPORT


def test_var_cvar_labels_and_meaning():
    for src in (FORECAST, ANALYSIS, REPORT):
        assert "Historical 1-day VaR 95% (5th percentile of daily log" in src
        assert re.search(r"losses were worse than this on about 5% of days",
                         src, re.IGNORECASE)
        assert "CVaR 95% (daily" in src
    # One computation, reused: Forecast risk tab + txt + PDF share it.
    assert FORECAST.count("historical_var_cvar(") == 1
    assert ANALYSIS.count("historical_var_cvar(") == 1
    # Positive-loss sign convention is labelled as such.
    assert "% loss" in FORECAST
    assert "% loss" in ANALYSIS


def test_all_pages_use_status_metadata_and_banner_apis():
    for src in (FORECAST, ANALYSIS, BACKTEST, DIAGNOSTICS):
        assert "get_working_tickers_status()" in src
        assert "load_data_with_metadata(" in src
        assert "render_data_banner(prices, ticker, volume=" in src
        assert "metadata=data_metadata" in src
        # Manual fallback when no tickers verify.
        assert "Stock ticker (manual)" in src
    # Only the Forecast page loads live; the rest are historical.
    assert "live=True" in FORECAST
    for src in (ANALYSIS, BACKTEST, DIAGNOSTICS):
        assert "live=False" in src
        assert "live=True" not in src


def test_future_dates_strictly_after_last_close_no_double_skip():
    assert "start=last_price_date," in FORECAST
    assert "last_price_date + pd.Timedelta" not in FORECAST


def test_annualisation_uses_trading_days_year_not_252():
    for name, src in ALL_SOURCES.items():
        assert "sqrt(252)" not in src, name
        assert "/ 252" not in src, name
    assert "TRADING_DAYS_YEAR" in FORECAST
    assert "TRADING_DAYS_YEAR" in ANALYSIS
    # A 252-day lookback window (Diagnostics quick backtest) is allowed.
    assert "min_train=252" in DIAGNOSTICS


def test_timestamps_are_cairo_labelled():
    for src in (FORECAST, BACKTEST, REPORT):
        assert "cairo_now()" in src
    for name, src in ALL_SOURCES.items():
        assert "datetime.now()" not in src, name
    assert "Cairo" in FORECAST
    assert "Cairo" in BACKTEST
    assert "Cairo" in REPORT


def test_macro_defaults_labelled_undated():
    assert FORECAST.count(
        "default value, undated — edit to current CBE/CAPMAS figures") >= 2


def test_deployment_files():
    config = tomllib.loads(_read(ROOT / ".streamlit" / "config.toml"))
    assert config["server"]["headless"] is True
    # Theme/toolbar kept.
    assert config["theme"]["base"] == "dark"
    assert config["client"]["toolbarMode"] == "minimal"

    dev = _read(ROOT / "requirements-dev.txt")
    assert "pytest==9.2.0" in dev
    assert "-r requirements.txt" in dev

    assert _read(ROOT / ".python-version").strip() == "3.12"


def test_report_pdf_with_naive_generated_at_and_descriptive_label():
    import report as rp

    pdf = rp.build_forecast_pdf(
        ticker="COMI.CA", ticker_name="Commercial International Bank",
        regime="neutral", weight_source="equal",
        s0=68.4, last_price_date="01 Aug 2026", forecast_days=15,
        generated_at=datetime(2026, 8, 3, 10, 30),  # naive: treated as Cairo
        exp_price=71.2, exp_ret=4.1, real_ret=2.6,
        prob_gain=0.58, prob_loss=0.42,
        sharpe=0.85, vol_ann=27.3,
        signal="Model mean above last close",
        model_rows=[dict(model="Ensemble", target=71.2, ret_pct=4.1,
                         p5=64.0, p95=79.0, loss_prob_pct=42,
                         signal="Model mean above last close")],
        risk_rows=[
            ("Historical 1-day VaR 95% (5th percentile of daily log "
             "returns, 01 Jan 2020–01 Aug 2026)",
             "2.310% loss",
             "Losses were worse than this on about 5% of days"),
        ],
    )
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 500
