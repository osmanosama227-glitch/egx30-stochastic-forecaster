"""
pages/4_🔬_Diagnostics.py — EGX30 Stochastic Forecaster: Model Diagnostics page.

Shows, for a single stock, what the Historical Diagnostics / Model
Suitability / Historical Stress Regime Detector engines (diagnostics.py)
actually found — independent of any forecast or stress scenario. This page
answers "why does the app think GARCH matters more than ARIMA for this
stock?", not "what will the price do?".
"""

import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from datetime import date

from common import (
    inject_css, EGX30, get_working_tickers_status, load_data_with_metadata,
    render_data_banner, validate_price_data,
)
from diagnostics import (
    HistoricalDiagnostics, HistoricalStressRegimeDetector,
    ModelSuitabilityEngine, ModelRoleClassifier, ModelRole,
    calibrate_heston_historical, calibrate_jump_diffusion,
    DEFAULT_JUMP_Z_THRESHOLD, STRUCTURALLY_BASELINE_MODELS,
)
from caching import diagnostics_cached, suitability_cached, stress_episodes_cached
from backtest import walk_forward_backtest, compute_performance_scores

st.set_page_config(
    page_title="EGX30 Forecaster · Diagnostics",
    page_icon="🔬",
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
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">🔬 MODEL DIAGNOSTICS</div>', unsafe_allow_html=True)

    ticker = _pick_ticker()

    start_date = date(2020, 1, 1)
    end_date   = date.today()

    st.markdown("---")

    with st.expander("Advanced Settings"):
        jump_z_threshold = st.slider(
            "Jump detection threshold (MAD z-score)", 2.0, 6.0, DEFAULT_JUMP_Z_THRESHOLD, 0.1,
            help="Robust MAD-based jump-detection threshold. Lower = more returns flagged as jumps."
        )
        run_quick_backtest = st.checkbox(
            "Also compute out-of-sample Performance (quick backtest)", value=False,
            help="Runs a small walk-forward backtest (2 folds) so this page can show real "
                 "Performance_i alongside Suitability_i, not suitability alone. Slower."
        )

    st.markdown("---")
    st.caption(
        "Everything on this page is derived strictly from this stock's own historical price "
        "data. Nothing here changes when you pick a stress scenario on the Forecast page."
    )

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
with st.spinner("Fetching price data…"):
    prices, data_metadata = load_data_with_metadata(
        ticker, start_date, end_date, live=False)
data_volume = _metadata_volume(data_metadata)

data_ok, data_errors, data_warnings = validate_price_data(prices, requested_models=["GBM"])
if not data_ok:
    for e in data_errors:
        st.error(e)
    st.stop()
for w in data_warnings:
    st.warning(w)

st.markdown(f"""
<div class="hero-wrap">
  <div class="hero-badge">🔬 MODEL DIAGNOSTICS</div>
  <div class="hero-title">{EGX30.get(ticker, ticker)} ({ticker})</div>
  <div class="hero-sub">
    Historical diagnostics, model suitability, and detected stress episodes for this stock —
    computed once from its own price history, independent of any forecast scenario.<br>
    Statistical / stochastic models — not financial advice
  </div>
</div>
""", unsafe_allow_html=True)

render_data_banner(prices, ticker, volume=data_volume, metadata=data_metadata)

diag = diagnostics_cached(ticker, prices, jump_z_threshold=jump_z_threshold)
episodes = stress_episodes_cached(ticker, prices)
suitability = suitability_cached(ticker, prices, jump_z_threshold=jump_z_threshold)

performance = None
if run_quick_backtest:
    with st.spinner("Running a quick out-of-sample backtest…"):
        metrics, _folds, _warns = walk_forward_backtest(
            prices, list(suitability.keys()), n_folds=2, test_horizon=10,
            min_train=252, n_paths_bt=100,
        )
        performance = compute_performance_scores(metrics)
        if not performance:
            st.warning("Backtest ran, but produced no usable Naive baseline to normalize "
                        "Performance against — showing Suitability only.")

roles = ModelRoleClassifier.classify(
    suitability, performance or {m: 50.0 for m in suitability}
)

# ─────────────────────────────────────────────
# SECTION 1 — HISTORICAL DIAGNOSTICS SUMMARY
# ─────────────────────────────────────────────
st.markdown("### Historical Return Characteristics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Annualised Volatility", f"{diag.ann_volatility*100:.1f}%")
c2.metric("Excess Kurtosis", f"{diag.excess_kurtosis:.2f}", help=">0 = fatter tails than Normal")
c3.metric("Autocorrelation (lag 1)", f"{diag.autocorr_lag1:+.3f}", help="Non-zero = some short-term predictability")
c4.metric("Jump Rate", f"{diag.jump_rate*100:.2f}% of days", help=f"MAD z-threshold = {jump_z_threshold}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Skewness", f"{diag.skewness:+.3f}")
c6.metric("Tail Ratio (99p/95p)", f"{diag.tail_ratio:.2f}")
c7.metric("Leverage Correlation", f"{diag.leverage_corr:+.3f}", help="Negative = falling prices → rising volatility")
c8.metric("Max Drawdown (full history)", f"{diag.max_drawdown*100:.1f}%")

st.caption(f"Based on {diag.n_obs:,} trading days of history.")

# ─────────────────────────────────────────────
# SECTION 2 — DETECTED HISTORICAL STRESS EPISODES
# ─────────────────────────────────────────────
st.markdown("### Detected Historical Stress Episodes")
st.markdown(
    "A period only counts as a stress episode if a **primary signal** (severe drawdown or "
    "elevated rolling volatility) is **confirmed** by a second signal (clustered extreme "
    "returns, or the primary signal persisting for several days) — a single isolated bad day "
    "is not enough on its own."
)

if episodes:
    ep_df = pd.DataFrame([{
        "Start": e.start_date, "End": e.end_date, "Days": e.duration,
        "Max Drawdown": f"{e.maximum_drawdown:.1%}",
        "Peak Rolling Vol (ann.)": f"{e.maximum_rolling_volatility:.1%}",
        "Extreme Returns": e.extreme_return_count,
        "Stress Score": e.stress_score,
        "Reason": e.detection_reason,
    } for e in sorted(episodes, key=lambda x: x.stress_score, reverse=True)])
    st.dataframe(ep_df, use_container_width=True, hide_index=True)
else:
    st.info(f"No confirmed stress episode was detected in {ticker}'s available history "
            f"(2020-present). Stress-scenario parameters for this stock will fall back to a "
            f"quantile-based estimate rather than a historical episode.")

# ─────────────────────────────────────────────
# SECTION 3 — MODEL SUITABILITY & ROLE DASHBOARD
# ─────────────────────────────────────────────
st.markdown("### Model Suitability & Role Dashboard")
if not performance:
    st.caption(
        "Performance shown below is a neutral placeholder (50/100) — check "
        "'Also compute out-of-sample Performance' in Advanced Settings for a real comparison, "
        "or run the Backtest page for this ticker."
    )

role_colors = {
    ModelRole.PRIMARY: "#0a8a63", ModelRole.SUPPORTING: "#0e6ba8",
    ModelRole.BASELINE: "#5a7a99", ModelRole.LOW_RELEVANCE: "#c9a227",
    ModelRole.EXCLUDED: "#c23050",
}

rows = []
for m in suitability:
    role = roles.get(m)
    perf_val = performance.get(m) if performance else None
    rows.append({
        "Model": m,
        "Suitability": suitability[m],
        "Performance": perf_val if perf_val is not None else "—",
        "Role": role.value if role else "—",
        "Structurally Baseline": "Yes" if m in STRUCTURALLY_BASELINE_MODELS else "No",
    })
role_df = pd.DataFrame(rows).sort_values("Suitability", ascending=False)
st.dataframe(role_df, use_container_width=True, hide_index=True)

fig = go.Figure()
fig.add_trace(go.Bar(
    x=role_df["Model"], y=role_df["Suitability"], name="Suitability",
    marker_color=[role_colors.get(roles.get(m), "#5a7a99") for m in role_df["Model"]],
))
fig.update_layout(
    template="plotly_dark", height=340, margin=dict(l=10, r=10, t=30, b=10),
    yaxis_title="Suitability (0-100)", showlegend=False,
    title="Suitability by model (color = assigned Role)",
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("""
**Why GBM and ARIMA are always `BASELINE` for stress purposes**

GBM is a continuous-diffusion baseline model — it can absorb an initial price shock and a
stressed drift/volatility level, but it has no mechanism for volatility clustering, stochastic
volatility, or discontinuous jumps. ARIMA is a linear time-series forecasting model, not a
stochastic-volatility or jump-risk engine.

This does **not** mean GBM/ARIMA are ignored or ineligible for the ensemble — their suitability
and out-of-sample performance are scored exactly like every other model above, and they can
still be strong ensemble contributors via `Score_i = alpha*Performance_i + beta*Suitability_i`.
It only means the stress engine doesn't route mechanism-specific stress (volatility clustering →
GARCH, stochastic volatility → Heston, jumps → Jump-Diffusion) through them, because they don't
structurally represent those mechanisms — they instead receive scenario-level shock and
drift/volatility stress only, as reference paths.
""")

# ─────────────────────────────────────────────
# SECTION 4 — HISTORICAL CALIBRATION (Heston / Jump-Diffusion)
# ─────────────────────────────────────────────
st.markdown("### Historical Calibration")
col_h, col_j = st.columns(2)

with col_h:
    st.markdown("**Heston (Historically Estimated)**")
    heston_calib = calibrate_heston_historical(prices)
    if isinstance(heston_calib, dict):
        st.error(f"CALIBRATION FAILED — {heston_calib.get('reason', 'unknown reason')}")
        st.caption("No fabricated fallback values are used in its place; the legacy hardcoded "
                    "kappa/rho parameterization is used instead when this happens (see Forecast page).")
    else:
        st.markdown(f"""
        | Parameter | Value |
        |---|---|
        | κ (mean reversion) | {heston_calib.kappa:.4f} |
        | θ (long-run variance) | {heston_calib.theta:.6f} |
        | ξ (vol-of-vol) | {heston_calib.xi:.4f} |
        | ρ (leverage) | {heston_calib.rho:+.3f} |
        | v₀ (current variance) | {heston_calib.v0:.6f} |
        """)
        st.success("OK — constraints satisfied (κ>0, θ>0, ξ≥0, -1≤ρ≤1, v₀≥0)")

with col_j:
    st.markdown("**Jump-Diffusion (MAD-based)**")
    jump_calib = calibrate_jump_diffusion(prices, z_threshold=jump_z_threshold)
    st.markdown(f"""
    | Parameter | Value |
    |---|---|
    | λ (jump intensity, per day) | {jump_calib.lam:.4f} |
    | μ_J (mean jump size) | {jump_calib.mu_j:+.4f} |
    | σ_J (jump size std dev) | {jump_calib.sigma_j:.4f} |
    | z-threshold used | {jump_calib.z_threshold} |
    """)
    if jump_calib.status == "OK":
        st.success("OK")
    else:
        st.warning(jump_calib.status)

st.markdown("---")
st.caption(
    "⚠ Educational use only. Suitability and role scores describe historical statistical fit, "
    "not future performance guarantees. See the Forecast page for probabilistic price "
    "projections and the Backtest page for out-of-sample validation."
)
