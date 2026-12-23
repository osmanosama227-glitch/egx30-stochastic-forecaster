"""
pages/2_📊_Analysis.py — EGX30 Stochastic Forecaster: Historical Analysis page.
Pure historical price behaviour — no forecasting models here.
For Monte Carlo price projections, see the "Forecast" page in the sidebar.
"""

import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from datetime import date
from scipy import stats

from common import (
    inject_css, EGX30, get_working_tickers_status, load_data_with_metadata,
    render_data_banner, validate_price_data, TRADING_DAYS_YEAR,
)
from metrics import historical_var_cvar

st.set_page_config(
    page_title="EGX30 Forecaster · Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)
inject_css()

def _pick_ticker():
    """Ticker selector with a manual fallback (Phase E data trust).

    get_working_tickers_status() returns (tickers, status). An empty list
    means no EGX30 ticker could be verified (e.g. Yahoo unreachable) — show
    that plainly and let the user type a ticker instead of crashing on a
    selectbox with no options / a None ticker."""
    working_tickers, ticker_status = get_working_tickers_status()
    if working_tickers:
        return st.selectbox(
            "Stock",
            options=working_tickers,
            format_func=lambda x: f"{x}  —  {EGX30.get(x, x)}"
        )
    _status_text = ""
    if isinstance(ticker_status, dict):
        _status_text = str(ticker_status.get("message")
                           or ticker_status.get("error")
                           or ticker_status.get("status") or "")
    elif ticker_status not in (None, True, ""):
        _status_text = str(ticker_status)
    st.error("No EGX30 tickers could be verified right now"
             + (f" ({_status_text})" if _status_text else "")
             + " — the data source may be unreachable.")
    st.warning("Enter a ticker manually below (for example COMI.CA). "
               "It will be checked when data is loaded.")
    manual_ticker = st.text_input(
        "Stock ticker (manual)", value="COMI.CA",
        help="Yahoo Finance symbol, usually the EGX code plus .CA, "
             "for example COMI.CA.").strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,19}", manual_ticker or ""):
        st.error("That ticker format does not look usable — use letters/digits "
                 "with an optional .CA suffix, for example COMI.CA.")
        st.stop()
    return manual_ticker


def _metadata_volume(metadata):
    """Volume series from load metadata, under whichever key it arrived."""
    if isinstance(metadata, dict):
        for _key in ("volume", "volumes", "Volume", "volume_series"):
            if metadata.get(_key) is not None:
                return metadata.get(_key)
    return None


# ─────────────────────────────────────────────
# SIDEBAR — Analysis options (independent of the Forecast page)
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">📊 HISTORICAL ANALYSIS</div>', unsafe_allow_html=True)

    ticker = _pick_ticker()

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        start_date = st.date_input("From", date(2020, 1, 1))
    with col_b:
        end_date   = st.date_input("To",   date.today())

    st.markdown("---")

    ma_options = st.multiselect(
        "Moving Averages (days)",
        [20, 50, 100, 200],
        default=[20, 50]
    )

    chart_scale = st.radio("Price Axis", ["Linear", "Log"], horizontal=True)

    show_returns = st.checkbox("Show return distribution", value=True)

    run = st.button("▶  LOAD ANALYSIS", use_container_width=True)
    if run:
        st.session_state["analysis_has_run"] = True
        for k in ["analysis_prices", "analysis_ticker_used", "analysis_params_used",
                  "analysis_data_metadata", "analysis_data_volume"]:
            st.session_state.pop(k, None)

# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hero-wrap">
  <div class="hero-badge">⬡ EGX30 STOCHASTIC FORECASTER · ANALYSIS</div>
  <div class="hero-title">Historical Price Analysis</div>
  <div class="hero-sub">
    Price history · Moving averages · Return distribution<br>
    No forecasting models are run on this page — pure historical data.<br>
    Statistical / stochastic models — not financial advice
  </div>
  <div class="hero-ticker">◉ {EGX30.get(ticker, ticker)}  ({ticker})</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# IDLE STATE
# ─────────────────────────────────────────────
if not st.session_state.get("analysis_has_run", False):
    st.markdown("""
    <div class="info-banner">
      ◆ Pick a stock and a date range, then press <b>LOAD ANALYSIS</b><br>
      ◆ Choose which moving averages to overlay on the price chart<br>
      ◆ Toggle the return distribution to see daily volatility and tail risk
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
params_key = (str(start_date), str(end_date), tuple(ma_options), chart_scale, show_returns)

needs = (run
         or "analysis_prices" not in st.session_state
         or st.session_state.get("analysis_ticker_used") != ticker
         or st.session_state.get("analysis_params_used") != params_key)

if needs:
    with st.spinner("Fetching price data…"):
        prices, data_metadata = load_data_with_metadata(
            ticker, start_date, end_date, live=False)
    data_volume = _metadata_volume(data_metadata)

    data_ok, data_errors, data_warnings = validate_price_data(prices, min_length=20)
    if not data_ok:
        for e in data_errors:
            st.error(e)
        st.stop()
    for w in data_warnings:
        st.warning(w)

    st.session_state.update(dict(
        analysis_prices=prices, analysis_ticker_used=ticker, analysis_params_used=params_key,
        analysis_data_metadata=data_metadata, analysis_data_volume=data_volume,
    ))
else:
    prices = st.session_state["analysis_prices"]
    data_metadata = st.session_state.get("analysis_data_metadata")
    data_volume = st.session_state.get("analysis_data_volume")

render_data_banner(prices, ticker, volume=data_volume, metadata=data_metadata)

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
chg_1d  = (prices.iloc[-1] / prices.iloc[-2] - 1) * 100 if len(prices) > 1 else 0.0
window_start = prices.iloc[0]
chg_period    = (prices.iloc[-1] / window_start - 1) * 100
hi_period  = float(prices.max())
lo_period  = float(prices.min())

st.markdown(f"""
<div class="metric-grid">
  <div class="mc mc-c">
    <div class="mc-label">Last Close · {prices.index[-1].strftime('%d %b %Y')}</div>
    <div class="mc-val">{float(prices.iloc[-1]):.2f}</div>
    <div class="mc-sub {'pos' if chg_1d >= 0 else 'neg'}">{'▲' if chg_1d >= 0 else '▼'} {abs(chg_1d):.2f}% vs prior close</div>
  </div>
  <div class="mc mc-g">
    <div class="mc-label">Period Return</div>
    <div class="mc-val" style="font-size:20px;">{chg_period:+.1f}%</div>
    <div class="mc-sub neu">{prices.index[0].strftime('%d %b %Y')} → {prices.index[-1].strftime('%d %b %Y')}</div>
  </div>
  <div class="mc mc-a">
    <div class="mc-label">Period High</div>
    <div class="mc-val" style="font-size:20px;">{hi_period:.2f}</div>
    <div class="mc-sub neu">EGP</div>
  </div>
  <div class="mc mc-p">
    <div class="mc-label">Period Low</div>
    <div class="mc-val" style="font-size:20px;">{lo_period:.2f}</div>
    <div class="mc-sub neu">EGP</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PRICE CHART
# ─────────────────────────────────────────────
afig = go.Figure()
afig.add_trace(go.Scatter(
    x=prices.index, y=prices.values,
    name="Close",
    line=dict(color="#ffffff", width=1.8),
    fill="tozeroy", fillcolor="rgba(255,255,255,0.04)",
    hovertemplate="%{x|%d %b %Y}<br><b>%{y:.2f} EGP</b><extra>Close</extra>"
))

MA_COLORS = {20: "#00c8ff", 50: "#00e5a0", 100: "#ffb830", 200: "#a855f7"}
for n in sorted(ma_options):
    ma = prices.rolling(n).mean()
    afig.add_trace(go.Scatter(
        x=prices.index, y=ma.values,
        name=f"{n}-Day MA",
        line=dict(color=MA_COLORS.get(n, "#888"), width=1.4, dash="dot"),
        hovertemplate="%{x|%d %b %Y}<br><b>%{y:.2f} EGP</b><extra>" + f"{n}-Day MA" + "</extra>"
    ))

afig.update_layout(
    template="plotly_dark", paper_bgcolor="#020408", plot_bgcolor="#070d16",
    height=500, margin=dict(l=16, r=24, t=48, b=16),
    title=dict(text=f"<b>{EGX30.get(ticker,ticker)}</b> ({ticker}) · {len(prices)} Trading Days",
                font=dict(size=13, color="#94a3b8"), x=0),
    legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11)),
    xaxis=dict(gridcolor="rgba(255,255,255,0.04)", tickfont=dict(size=11)),
    yaxis=dict(gridcolor="rgba(255,255,255,0.04)", title="Price (EGP)", tickfont=dict(size=11),
               type="log" if chart_scale == "Log" else "linear"),
    hovermode="x unified",
)
st.plotly_chart(afig, use_container_width=True)

# ─────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────
_export_df = pd.DataFrame({"Date": prices.index, "Close": prices.values})
for n in sorted(ma_options):
    _export_df[f"{n}D MA"] = prices.rolling(n).mean().values
_export_df["Daily Return %"] = (np.log(prices / prices.shift(1)) * 100).values
_export_df["Date"] = _export_df["Date"].dt.strftime("%d %b %Y")
st.download_button(
    "⬇ Download Price History CSV",
    _export_df.to_csv(index=False).encode("utf-8-sig"),
    f"{ticker}_price_history.csv", "text/csv",
)

# ─────────────────────────────────────────────
# RETURN DISTRIBUTION (optional)
# ─────────────────────────────────────────────
if show_returns:
    lr = np.log(prices / prices.shift(1)).dropna()
    c1, c2 = st.columns(2)

    # Historical VaR/CVaR computed once (positive loss magnitudes;
    # p5_return is the 5th-percentile daily log return itself).
    _hist_var = historical_var_cvar(lr)
    _hist_start = lr.index[0].strftime("%d %b %Y") if len(lr) else "n/a"
    _hist_end = lr.index[-1].strftime("%d %b %Y") if len(lr) else "n/a"
    _var95_label = (f"Historical 1-day VaR 95% (5th percentile of daily log "
                    f"returns, {_hist_start}–{_hist_end})")
    _cvar95_label = (f"Historical 1-day CVaR 95% (daily; average loss on the "
                     f"worst ~5% of days, {_hist_start}–{_hist_end})")
    with c1:
        v95 = float(_hist_var["p5_return"]) * 100
        hf = go.Figure()
        hf.add_trace(go.Histogram(x=lr * 100, nbinsx=60, marker_color="#00c8ff",
                                   marker_line_width=0, opacity=0.75, name="Returns"))
        hf.add_vline(x=v95, line_color="#ffb830", line_dash="dash",
                     annotation_text=f"Historical 1-day VaR 95% (5th pct return): {v95:.2f}%",
                     annotation_font_size=11, annotation_font_color="#ffb830")
        hf.update_layout(
            template="plotly_dark", paper_bgcolor="#020408", plot_bgcolor="#070d16",
            height=340, margin=dict(l=16, r=16, t=44, b=16),
            title=dict(text="Daily Return Distribution", font=dict(size=13, color="#94a3b8"), x=0),
            xaxis=dict(title="Daily Return (%)", gridcolor="rgba(255,255,255,0.04)"),
            yaxis=dict(title="Frequency", gridcolor="rgba(255,255,255,0.04)"),
        )
        st.plotly_chart(hf, use_container_width=True)

    with c2:
        rv = lr.rolling(21).std() * np.sqrt(TRADING_DAYS_YEAR) * 100
        vf = go.Figure()
        vf.add_trace(go.Scatter(x=rv.index, y=rv.values, fill="tozeroy",
                                 fillcolor="rgba(168,85,247,0.12)",
                                 line=dict(color="#a855f7", width=2), name="21d Rolling Vol"))
        vf.update_layout(
            template="plotly_dark", paper_bgcolor="#020408", plot_bgcolor="#070d16",
            height=340, margin=dict(l=16, r=16, t=44, b=16),
            title=dict(text="Rolling 21-Day Volatility (Annualised)", font=dict(size=13, color="#94a3b8"), x=0),
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            yaxis=dict(title="Volatility (%)", gridcolor="rgba(255,255,255,0.04)"),
        )
        st.plotly_chart(vf, use_container_width=True)

    maxdd = float((prices / prices.cummax() - 1).min() * 100)
    stats_df = pd.DataFrame({
        "Metric": ["Avg Daily Return", "Daily Volatility", "Annualised Volatility",
                   _var95_label, _cvar95_label,
                   "Max Drawdown", "Skewness", "Excess Kurtosis", "Trading Days"],
        "Value": [f"{float(lr.mean())*100:.3f}%", f"{float(lr.std())*100:.3f}%",
                  f"{float(lr.std())*np.sqrt(TRADING_DAYS_YEAR)*100:.1f}%",
                  f"{float(_hist_var['var95_loss'])*100:.3f}% loss",
                  f"{float(_hist_var['cvar95_loss'])*100:.3f}% loss",
                  f"{maxdd:.2f}%",
                  f"{float(stats.skew(lr)):.3f}", f"{float(stats.kurtosis(lr)):.3f}", f"{len(lr):,}"],
        "Meaning": ["Mean daily log return", "Std of daily log returns",
                    f"Daily vol x sqrt({TRADING_DAYS_YEAR} trading days/year)",
                    "Losses were worse than this on about 5% of days "
                    f"(5th-percentile daily log return {v95:.3f}%; "
                    f"n={int(_hist_var['n']):,} days) — not a maximum loss",
                    "Average loss on the worst ~5% of days (daily)",
                    "Worst peak-to-trough", ">0 = right-skewed",
                    ">0 = fat tails", "History used"],
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

st.markdown("""
<div class="info-banner" style="margin-top:0;">
  ◆ This page covers <b>historical price behaviour only</b> — no forecast data.
  Open the <b>Forecast</b> page in the sidebar for model projections.
</div>
""", unsafe_allow_html=True)
