"""
app.py — EGX30 Stochastic Forecaster: Home page.
Entry point for the Streamlit multipage app. Use the sidebar to open
the Forecast page (Monte Carlo projections) or the Analysis page
(pure historical price behaviour) — each has its own options.
"""

import streamlit as st
from common import inject_css

st.set_page_config(
    page_title="EGX30 Stochastic Forecaster",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded"
)
inject_css()

with st.sidebar:
    st.markdown('<div class="sidebar-title">⬡ EGX30 STOCHASTIC FORECASTER</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:12px;color:#5a7a99;line-height:1.7;">'
        'Pick a page above — <b style="color:#e8f4ff;">Forecast</b>, '
        '<b style="color:#e8f4ff;">Backtest</b>, or '
        '<b style="color:#e8f4ff;">Analysis</b> — each has its own options.</div>',
        unsafe_allow_html=True
    )

st.markdown("""
<div class="hero-wrap">
  <div class="hero-badge">⬡ EGX30 STOCHASTIC FORECASTER · v10.0 — Market Intelligence &amp; Stochastic Risk Platform</div>
  <div class="hero-title">Egyptian Market Intelligence</div>
  <div class="hero-sub">
    Four independent pages, each with its own options in the sidebar:<br>
    <b>Forecast</b> — Monte Carlo price projection up to 30 trading days ahead<br>
    <b>Backtest</b> — walk-forward, out-of-sample validation — drives data-driven ensemble weights<br>
    <b>Analysis</b> — pure historical price behaviour, moving averages, return distribution<br>
    <b>Diagnostics</b> — historical model suitability, calibration and stress episodes<br>
    Statistical / stochastic models — not financial advice
  </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("""
    <div class="mc mc-g" style="min-height:180px;">
      <div class="mc-label">📈 FORECAST PAGE</div>
      <div class="mc-val" style="font-size:18px;">Monte Carlo Projections</div>
      <div class="mc-sub neu" style="margin-top:10px;line-height:1.8;">
        GBM · GJR-GARCH (skew-t) · Jump-Diffusion · ARIMA · Heston · Regime-Switching · Ensemble<br>
        Up to 30 trading days · Market sentiment · Shock scenarios
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/1_📈_Forecast.py", label="Open Forecast", icon="📈")

with col2:
    st.markdown("""
    <div class="mc mc-p" style="min-height:180px;">
      <div class="mc-label">🧪 BACKTEST PAGE</div>
      <div class="mc-val" style="font-size:18px;">Walk-Forward Validation</div>
      <div class="mc-sub neu" style="margin-top:10px;line-height:1.8;">
        Expanding-window · no look-ahead · out-of-sample<br>
        RMSE / MAE / directional accuracy · drives ensemble weights
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/3_🧪_Backtest.py", label="Open Backtest", icon="🧪")

with col3:
    st.markdown("""
    <div class="mc mc-c" style="min-height:180px;">
      <div class="mc-label">📊 ANALYSIS PAGE</div>
      <div class="mc-val" style="font-size:18px;">Historical Price Analysis</div>
      <div class="mc-sub neu" style="margin-top:10px;line-height:1.8;">
        Price history · Moving averages (20/50/100/200)<br>
        Return distribution · Rolling volatility · No forecasting
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/2_📊_Analysis.py", label="Open Analysis", icon="📊")

with col4:
    st.markdown("""
    <div class="mc mc-g" style="min-height:180px;">
      <div class="mc-label">🔬 DIAGNOSTICS PAGE</div>
      <div class="mc-val" style="font-size:18px;">Model Suitability & Calibration</div>
      <div class="mc-sub neu" style="margin-top:10px;line-height:1.8;">
        Historical diagnostics · Suitability scores · Model roles<br>
        Heston / Jump calibration · Stress episodes
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("pages/4_🔬_Diagnostics.py", label="Open Diagnostics", icon="🔬")

st.markdown("""
<div class="disclaimer" style="margin-top:22px;">
  ⚠ <b>DISCLAIMER — Educational Use Only.</b>
  Forecasts are probabilistic outputs from statistical models fitted to historical price data.
  They do not constitute financial advice. Consult a licensed financial advisor before investing.
</div>
""", unsafe_allow_html=True)
