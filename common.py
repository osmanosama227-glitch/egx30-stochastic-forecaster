"""
common.py — shared code for the EGX30 Stochastic Forecaster multipage app.
Imported by every page under pages/. Holds styling, constants, data
loading, and the forecasting engine (regime detection, GBM/GJR-GARCH/
Jump-Diffusion/ARIMA/Heston/regime-switching, ensemble blending, shocks).
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA

try:
    from arch import arch_model
    from arch.univariate.distribution import SkewStudent
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    SkewStudent = None

try:
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    MARKOV_AVAILABLE = True
except ImportError:  # pragma: no cover
    MARKOV_AVAILABLE = False

# diagnostics.py provides historical (non-hardcoded) Heston/Jump-Diffusion
# calibration, used by run_heston_calibrated()/run_jump_diffusion_calibrated()
# below. Import is optional at module load so common.py doesn't hard-fail if
# diagnostics.py isn't present yet in an older checkout.
try:
    from diagnostics import calibrate_heston_historical, calibrate_jump_diffusion
    DIAGNOSTICS_AVAILABLE = True
except ImportError:
    DIAGNOSTICS_AVAILABLE = False

# Phase E: EGX calendar + descriptive metrics live in their own modules;
# re-exported here so existing pages keep importing them from common.
# egx_bdate_range(start, periods) returns trading days STRICTLY AFTER
# start (the old local version included start itself) — callers wanting
# "the next forecast days after the last close" pass the last close date
# directly, NOT last_close + 1 day. TRADING_DAYS_YEAR (242) is the ONE
# annualisation constant for the whole app; do not reintroduce 252.
# signal_label(ret_pct, prob_loss, horizon_days=10) is descriptive only
# (no BUY/SELL advice) — see metrics.py.
from egx_calendar import (  # noqa: F401  (re-exported)
    TRADING_DAYS_YEAR,
    egx_bdate_range,
    egx_trading_days_between,
    is_egx_trading_day,
    calendar_coverage,
)
from metrics import signal_label, cairo_now  # noqa: F401  (re-exported)

# ─────────────────────────────────────────────
# ENSEMBLE SCORING DEFAULTS (implementation_plan_v5_final.md, Locked Decisions 8-9)
# ─────────────────────────────────────────────
# Score_i = ALPHA*Performance_i + BETA*Suitability_i   (ALPHA + BETA == 1)
DEFAULT_ALPHA = 0.60   # weight on out-of-sample walk-forward Performance
DEFAULT_BETA  = 0.40   # weight on historical Suitability (diagnostics.py)
# w_final = GAMMA*w_data + (1-GAMMA)*(1/N)  — shrinkage toward equal weight
DEFAULT_GAMMA = 0.80

# Phase C pooled-path ensemble: paths retained per model result for
# mixture pooling (and backtest CRPS samples). 1000 paths x 30 days x
# 8 bytes = 240 KB per model — small enough for session/cache (caching.py
# bounds entries), large enough that pooled quantiles are stable. The
# Forecast chart still displays only the first 25.
RETAINED_PATHS = 1000
# Pooled ensemble sample size (paths drawn across models ∝ weights).
ENSEMBLE_POOL_SIZE = 5000

# Phase D: canonical model keys. Keys stay STABLE across upgrades (the
# "GARCH" key now runs GJR-GARCH skew-t) so saved backtest weights and
# conformal calibration records from earlier phases still line up; the
# display label carries the upgrade. Regime-Switching is the 6th model.
ALL_MODEL_KEYS = ["GBM", "GARCH", "Jump-Diffusion", "ARIMA", "Heston",
                  "Regime-Switching"]
MODEL_DISPLAY_LABELS = {
    "GBM": "GBM",
    "GARCH": "GJR-GARCH (skew-t)",
    "Jump-Diffusion": "Jump-Diffusion",
    "ARIMA": "ARIMA (AICc-selected)",
    "Heston": "Heston",
    "Regime-Switching": "Regime-Switching (2-state)",
    "Ensemble": "Ensemble",
}
# Phase D EWMA vol-state blend for GBM/Jump-Diffusion. Internal toggle
# (not UI): evaluation in phase-d-evaluation.json decides the default.
USE_EWMA_VOL_BLEND = False  # Phase D evaluation: REJECTED (DGP-C coverage90 GBM .84->.76, Jump .80->.76; see phase-d-evaluation.json)
EWMA_LAMBDA = 0.94


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

# egx_bdate_range / TRADING_DAYS_YEAR are imported from egx_calendar at
# the top of this file (Phase E) and re-exported for existing callers.

# ─────────────────────────────────────────────
# CSS  (call inject_css() once per page, right after st.set_page_config)
# ─────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    :root {
      --bg-void:   #020408;
      --bg-panel:  #070d16;
      --bg-card:   #0d1625;
      --border:    rgba(0,200,255,0.12);
      --border-hi: rgba(0,200,255,0.35);
      --cyan:   #00c8ff;
      --green:  #00e5a0;
      --amber:  #ffb830;
      --red:    #ff4d6d;
      --purple: #a855f7;
      --pink:   #ff6b9d;
      --txt:    #e8f4ff;
      --muted:  #5a7a99;
    }
    
    /* ── reset & base ── */
    html, body, .stApp {
      background: var(--bg-void) !important;
      color: var(--txt);
      font-family: 'Inter', sans-serif;
      font-size: 14px;
      -webkit-font-smoothing: antialiased;
    }
    .block-container { padding: 1.5rem 2rem; max-width: 100%; }
    
    /* ── sidebar ── */
    section[data-testid="stSidebar"] {
      background: var(--bg-panel) !important;
      border-right: 1px solid var(--border) !important;
    }
    /* Target text nodes only — do NOT apply to SVG or path elements (that breaks arrow icons) */
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div,
    section[data-testid="stSidebar"] button,
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] select,
    section[data-testid="stSidebar"] textarea,
    section[data-testid="stSidebar"] li {
      font-family: 'Inter', sans-serif !important;
      color: var(--txt) !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div { font-size: 13px; }
    section[data-testid="stSidebar"] label {
      color: var(--cyan) !important;
      font-size: 11px !important;
      text-transform: uppercase;
      letter-spacing: 1px;
    }
    
    /* ── sidebar expander (fixes the "arrow" text glitch) ── */
    section[data-testid="stSidebar"] [data-testid="stExpander"] {
      background: rgba(13,22,37,0.7) !important;
      border: 1px solid var(--border) !important;
      border-radius: 12px !important;
      overflow: hidden;
      margin-bottom: 4px;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
      padding: 11px 16px !important;
      border: none !important;
      background: transparent !important;
      color: var(--cyan) !important;
      font-size: 12px !important;
      font-weight: 600 !important;
      letter-spacing: 1.2px !important;
      text-transform: uppercase !important;
      cursor: pointer !important;
      list-style: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
      background: rgba(0,200,255,0.05) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary::-webkit-details-marker {
      display: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
      color: var(--cyan) !important;
      fill: var(--cyan) !important;
    }
    /* Material icon ligatures (expander arrow etc.) must keep their icon
       font — the sidebar Inter rule above otherwise renders the raw
       ligature text ("arrow_right") overlapping the label. */
    section[data-testid="stSidebar"] [data-testid="stIconMaterial"],
    section[data-testid="stSidebar"] span[class*="material-symbols"],
    .stApp [data-testid="stIconMaterial"],
    .stApp span[class*="material-symbols"],
    .stApp span[class*="material-icons"] {
      font-family: 'Material Symbols Rounded', 'Material Symbols Outlined',
                   'Material Icons' !important;
      font-size: 20px !important;
      letter-spacing: normal !important;
      text-transform: none !important;
      line-height: 1 !important;
      flex: 0 0 auto !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
      display: flex !important;
      align-items: center !important;
      gap: 8px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
      padding: 4px 12px 12px !important;
      border-top: 1px solid var(--border) !important;
    }
    .sidebar-title {
      font-size: 11px; font-weight: 600; letter-spacing: 2px;
      text-transform: uppercase; color: var(--cyan);
      padding: 0 0 14px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
    }
    
    /* ── hero ── */
    .hero-wrap {
      padding: 36px 44px; border-radius: 20px;
      border: 1px solid var(--border-hi);
      background: linear-gradient(135deg, #060e1c, #0a1628 50%, #060c18);
      margin-bottom: 24px; overflow: hidden;
    }
    .hero-badge {
      display: inline-block; font-size: 11px; font-weight: 500;
      letter-spacing: 2px; text-transform: uppercase;
      color: var(--cyan); background: rgba(0,200,255,0.08);
      border: 1px solid rgba(0,200,255,0.2); padding: 4px 14px;
      border-radius: 20px; margin-bottom: 14px;
    }
    .hero-title {
      font-family: 'Plus Jakarta Sans', sans-serif; font-size: 36px; font-weight: 800;
      background: linear-gradient(90deg, #fff, var(--cyan));
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      background-clip: text; margin-bottom: 8px;
    }
    .hero-sub  { font-size: 13px; color: var(--muted); line-height: 1.8; }
    .hero-ticker {
      display: inline-block; font-family: 'JetBrains Mono', monospace;
      font-size: 12px; color: var(--green);
      background: rgba(0,229,160,0.08); border: 1px solid rgba(0,229,160,0.2);
      padding: 5px 14px; border-radius: 20px; margin-top: 14px;
    }
    
    /* ── metric cards ── */
    .metric-grid {
      display: grid; grid-template-columns: repeat(4,1fr);
      gap: 14px; margin-bottom: 22px;
    }
    @media (max-width: 900px) {
      .metric-grid { grid-template-columns: repeat(2,1fr); }
    }
    @media (max-width: 520px) {
      .metric-grid { grid-template-columns: 1fr; }
    }
    .mc {
      background: var(--bg-card); border: 1px solid var(--border);
      border-radius: 16px; padding: 20px; position: relative; overflow: hidden;
    }
    .mc::before {
      content: ''; position: absolute; top: 0; left: 0; right: 0;
      height: 2px; border-radius: 16px 16px 0 0;
    }
    .mc-c::before { background: linear-gradient(90deg, var(--cyan),   transparent); }
    .mc-g::before { background: linear-gradient(90deg, var(--green),  transparent); }
    .mc-a::before { background: linear-gradient(90deg, var(--amber),  transparent); }
    .mc-p::before { background: linear-gradient(90deg, var(--purple), transparent); }
    .mc-label { font-size: 10px; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
    .mc-val   { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 24px; font-weight: 700; line-height: 1; }
    .mc-sub   { font-size: 11px; font-weight: 500; margin-top: 6px; }
    .pos { color: var(--green); }
    .neg { color: var(--red);   }
    .neu { color: var(--muted); }

    /* ── keyboard accessibility: visible focus ring on every interactive
       element, using the same cyan accent as the rest of the design ── */
    a:focus-visible, button:focus-visible, input:focus-visible,
    select:focus-visible, textarea:focus-visible, [role="slider"]:focus-visible,
    [tabindex]:focus-visible {
      outline: 2px solid var(--cyan) !important;
      outline-offset: 2px !important;
      border-radius: 4px;
    }
    
    /* ── probability bar ── */
    .prob-bar-wrap {
      background: var(--bg-card); border: 1px solid var(--border);
      border-radius: 16px; padding: 20px 24px; margin-bottom: 22px;
    }
    .prob-bar-title { font-size: 11px; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase; color: var(--muted); margin-bottom: 14px; }
    .prob-bar { height: 28px; border-radius: 10px; display: flex; overflow: hidden; margin-bottom: 8px; }
    .prob-down { background: linear-gradient(90deg, #ff4d6d, #ff8a9a); }
    .prob-up   { background: linear-gradient(90deg, #00e5a0, #00c8ff); }
    .prob-labels { display: flex; justify-content: space-between; font-size: 12px; font-weight: 600; }
    
    /* ── regime badge ── */
    .regime-badge {
      display: inline-block; font-size: 12px; font-weight: 600;
      letter-spacing: 1px; text-transform: uppercase;
      padding: 5px 14px; border-radius: 20px; margin-bottom: 16px;
    }
    .regime-bull    { background: rgba(0,229,160,0.1);  border: 1px solid rgba(0,229,160,0.3);  color: var(--green); }
    .regime-bear    { background: rgba(255,77,109,0.1); border: 1px solid rgba(255,77,109,0.3); color: var(--red);   }
    .regime-neutral { background: rgba(255,184,48,0.1); border: 1px solid rgba(255,184,48,0.3); color: var(--amber); }
    
    /* ── banners ── */
    .shock-banner {
      background: rgba(255,184,48,0.05); border: 1px solid rgba(255,184,48,0.25);
      border-left: 3px solid var(--amber); border-radius: 10px;
      padding: 12px 16px; font-size: 12px; color: var(--amber);
      line-height: 1.7; margin-bottom: 16px;
    }
    .disclaimer {
      background: rgba(255,77,109,0.03); border: 1px solid rgba(255,77,109,0.12);
      border-left: 3px solid var(--red); border-radius: 10px;
      padding: 12px 16px; font-size: 11px; color: var(--muted);
      line-height: 1.7; margin-top: 22px;
    }
    .info-banner {
      background: rgba(0,200,255,0.04); border: 1px solid rgba(0,200,255,0.15);
      border-left: 3px solid var(--cyan); border-radius: 10px;
      padding: 16px 20px; font-size: 13px; color: var(--muted); line-height: 1.8;
    }
    .banner-success {
      background: rgba(0,229,160,0.05); border: 1px solid rgba(0,229,160,0.25);
      border-left: 3px solid var(--green); border-radius: 10px;
      padding: 12px 16px; font-size: 12px; color: var(--green);
      line-height: 1.7; margin-bottom: 16px;
    }

    /* ── generic badges (regime badges reuse these tokens; also used for
       non-regime status like ensemble weight source) ── */
    .badge-success {
      display: inline-block; font-size: 12px; font-weight: 600;
      letter-spacing: 1px; text-transform: uppercase;
      padding: 5px 14px; border-radius: 20px; margin-bottom: 16px;
      background: rgba(0,229,160,0.1); border: 1px solid rgba(0,229,160,0.3); color: var(--green);
    }
    .badge-neutral {
      display: inline-block; font-size: 12px; font-weight: 600;
      letter-spacing: 1px; text-transform: uppercase;
      padding: 5px 14px; border-radius: 20px; margin-bottom: 16px;
      background: rgba(255,184,48,0.1); border: 1px solid rgba(255,184,48,0.3); color: var(--amber);
    }
    
    /* ── model table ── */
    .model-table { width: 100%; border-collapse: collapse; font-size: 13px; }
    .model-table th {
      text-transform: uppercase; letter-spacing: 1px; font-size: 10px;
      font-weight: 600; color: var(--cyan); border-bottom: 1px solid var(--border);
      padding: 8px 12px; text-align: left;
    }
    .model-table td { padding: 10px 12px; border-bottom: 1px solid var(--border); color: var(--txt); }
    .model-table tr:hover td { background: rgba(0,200,255,0.03); }
    
    /* ── legend chips (replace cluttered Plotly legend) ── */
    .legend-row {
      display: flex; flex-wrap: wrap; gap: 10px;
      margin: 0 0 12px; padding: 12px 16px;
      background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px;
    }
    .legend-chip {
      display: flex; align-items: center; gap: 6px;
      font-size: 11px; font-weight: 600; letter-spacing: 0.5px;
      color: var(--txt); padding: 4px 10px;
      background: rgba(255,255,255,0.04); border-radius: 20px;
    }
    .legend-dot  { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
    .legend-dash { width: 18px; height: 2px;  border-radius: 1px; flex-shrink: 0; }
    
    /* ── buttons ── */
    .stButton > button {
      width: 100%;
      background: linear-gradient(135deg, #0e3460, #083d5e);
      border: 1px solid var(--border-hi) !important;
      color: var(--cyan) !important;
      border-radius: 12px !important;
      padding: 14px !important;
      font-family: 'Inter', sans-serif !important;
      font-size: 13px !important; font-weight: 600 !important;
      letter-spacing: 1.5px !important; text-transform: uppercase !important;
    }
    
    /* ── misc widgets ── */
    div[data-baseweb="select"] > div {
      background: var(--bg-card) !important;
      border: 1px solid var(--border) !important;
      border-radius: 10px !important;
    }
    div[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
    .stTabs [data-baseweb="tab-list"] { background: transparent !important; border-bottom: 1px solid var(--border) !important; }
    .stTabs [data-baseweb="tab"] {
      font-size: 12px !important; font-weight: 500 !important;
      letter-spacing: 1px !important; text-transform: uppercase !important;
      color: var(--muted) !important; background: transparent !important;
      border: none !important; padding: 10px 18px !important;
    }
    .stTabs [aria-selected="true"] {
      color: var(--cyan) !important;
      border-bottom: 2px solid var(--cyan) !important;
      background: rgba(0,200,255,0.05) !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# EGX30 TICKERS
# ─────────────────────────────────────────────
EGX30 = {
    "COMI.CA":"Commercial International Bank", "TMGH.CA":"Talaat Moustafa Group",
    "EAST.CA":"Eastern Company",               "FWRY.CA":"Fawry",
    "HRHO.CA":"EFG Holding",                   "EFIH.CA":"eFinance Investment Group",
    "ETEL.CA":"Telecom Egypt",                 "BTFH.CA":"Beltone Holding",
    "ABUK.CA":"Abu Qir Fertilizers",           "PHDC.CA":"Palm Hills Development",
    "OCDI.CA":"Orascom Development Egypt",     "HELI.CA":"Heliopolis Housing",
    "MNHD.CA":"Madinet Nasr Housing",          "ESRS.CA":"Ezz Steel",
    "SWDY.CA":"Elsewedy Electric",             "AMOC.CA":"Alexandria Mineral Oils",
    "ALCN.CA":"Alexandria Containers",         "EKHO.CA":"Egypt Kuwait Holding",
    "JUFO.CA":"Juhayna Food Industries",       "ORWE.CA":"Oriental Weavers",
    "AUTO.CA":"GB Corp",                       "CNFN.CA":"Contact Financial",
    "CICH.CA":"CI Capital Holding",            "EFID.CA":"Edita Food Industries",
    "EGAL.CA":"Egypt Aluminum",
}

# ─────────────────────────────────────────────
# DATA LOADING (Phase E)
# ─────────────────────────────────────────────
# Honest-data rules for this layer:
#   * `end` is INCLUSIVE. yfinance's `end` is exclusive, so we pass
#     end + 1 day — never end + 7 (the old code fetched a week past the
#     requested window, which silently leaked future prices into
#     historical/backtest windows). With live=True the end is additionally
#     capped at today in Cairo, so a "live" request can never ask for
#     future-dated rows.
#   * Prices are Yahoo Finance ADJUSTED closes (auto_adjust=True): splits
#     and dividends are already folded in. Say so wherever they are shown
#     (render_data_banner does).
#   * The EGX30 dict above is TODAY'S constituents. Any backtest over it
#     has survivorship bias — names that left the index (often after doing
#     badly) are missing. SURVIVORSHIP_NOTE states this; do not drop it.
#   * Flagged jumps / zero-return days are REPORTED, never deleted:
#     EGX price limits, halts and corporate actions produce real prints
#     that look like outliers, and deleting them would flatter every
#     volatility/coverage number downstream.
DATA_SOURCE = "Yahoo Finance"
SURVIVORSHIP_NOTE = (
    "Universe is today's EGX30 constituents only (survivorship bias): "
    "stocks that left the index are missing from this history, so "
    "historical/backtest results are flattered relative to what was "
    "actually investable at the time."
)
PRICE_LIMIT_NOTE = (
    "EGX daily price limits and trading halts can truncate or delay "
    "moves; large flagged jumps may be limit hits, halts, corporate "
    "actions or data errors. They are flagged, not deleted."
)
# A daily log return beyond ±35% (≈ +42% / −30% simple) is not a normal
# EGX print even with price limits; >8 robust (MAD) sigmas is the
# scale-free version of the same flag. Either one flags the day.
JUMP_LOGRET_THRESHOLD = 0.35
JUMP_ROBUST_SIGMA_THRESHOLD = 8.0
STALE_TRADING_DAYS = 3        # last close older than this (EGX days) = stale
ZERO_RETURN_WARN_PCT = 20.0   # % of zero-return days that triggers a warning


def _as_date(value):
    """Coerce str/date/datetime/Timestamp to a naive normalized Timestamp
    (wall-clock date; any tz is stripped, not converted, so a Cairo
    midnight stays that calendar date). Returns None if unparseable."""
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _cairo_today():
    """Today's date in Cairo (via metrics.cairo_now), as a Timestamp."""
    try:
        return _as_date(cairo_now())
    except Exception:
        return pd.Timestamp.today().normalize()


def _extract_field(data, field, ticker):
    """Pull one field ('Close'/'Volume', case-insensitive; 'Adj Close'
    accepted for Close) out of a flat or MultiIndex yfinance frame.

    Returns (series_or_None, error_or_None, tickers_found).
    Never blindly takes iloc[:, 0]: with several tickers present and no
    `ticker` given, that would silently return whichever ticker Yahoo
    happened to put first — an error is returned instead."""
    wanted = {field.lower()}
    if field.lower() == "close":
        wanted.add("adj close")
    if not isinstance(data.columns, pd.MultiIndex):
        for col in data.columns:
            if str(col).strip().lower() in wanted:
                return data[col], None, []
        return None, f"no '{field}' column (have: {list(data.columns)})", []
    # MultiIndex: one level holds field names, the other ticker(s).
    field_level = None
    for lvl in range(data.columns.nlevels):
        vals = {str(v).strip().lower() for v in data.columns.get_level_values(lvl)}
        if vals & wanted:
            field_level = lvl
            break
    if field_level is None:
        return None, f"no '{field}' level in MultiIndex columns", []
    other_levels = [l for l in range(data.columns.nlevels) if l != field_level]
    tickers_found = []
    for lvl in other_levels:
        for v in data.columns.get_level_values(lvl):
            if v not in tickers_found:
                tickers_found.append(v)
    # Prefer the exact field name over the Adj Close fallback.
    field_name = None
    level_vals = list(data.columns.get_level_values(field_level))
    for cand in (field, "Adj Close"):
        for v in level_vals:
            if str(v).strip().lower() == cand.lower():
                field_name = v
                break
        if field_name is not None:
            break
    sub = data.xs(field_name, axis=1, level=field_level)
    if isinstance(sub, pd.Series):
        return sub, None, tickers_found
    # sub is a DataFrame over the remaining level(s) = tickers.
    if ticker is not None:
        for col in sub.columns:
            if str(col) == str(ticker):
                return sub[col], None, tickers_found
        return None, (f"ticker '{ticker}' not in downloaded data "
                      f"(have: {list(sub.columns)})"), tickers_found
    if sub.shape[1] == 1:
        return sub.iloc[:, 0], None, tickers_found
    return None, (f"multiple tickers present {list(sub.columns)} and no "
                  f"ticker= given; refusing to guess which one is wanted"), tickers_found


def clean_price_data(data, ticker=None):
    """Pure cleaning of a raw price download. No network, no Streamlit.

    Accepts a DataFrame (flat columns, or MultiIndex columns as returned
    by yfinance — the Close level is selected, plus the `ticker` level
    when several tickers are present) or a bare Series of closes.

    Cleaning, in order: parse dates (unparseable dropped), strip tz
    (wall date kept), normalize to midnight, sort by date, dedupe dates
    keeping the LAST print, drop closes that are NaN / ±inf / <= 0.
    Volume, when present, is aligned to the surviving close dates;
    invalid volume (NaN/inf/negative) becomes NaN, the row is kept.
    Flagged jumps are NOT removed here (see validate_price_data).

    Returns (close, volume_or_None, report):
      close   float Series named 'Close', sorted DatetimeIndex (may be
              empty — check report['error']).
      volume  float Series named 'Volume' on the same index, or None
              when the input carried no volume.
      report  dict: n_input, n_output, dropped_dup (alias
              dropped_duplicate_dates), dropped_invalid (total bad
              closes) with dropped_nan / dropped_inf /
              dropped_nonpositive breakdown, dropped_bad_index,
              volume_available, volume_invalid_set_nan, ticker,
              tickers_found, error (None on success, else a message).
    """
    report = {
        "n_input": 0, "n_output": 0,
        "dropped_dup": 0, "dropped_duplicate_dates": 0,
        "dropped_invalid": 0, "dropped_nan": 0, "dropped_inf": 0,
        "dropped_nonpositive": 0, "dropped_bad_index": 0,
        "volume_available": False, "volume_invalid_set_nan": 0,
        "ticker": ticker, "tickers_found": [], "error": None,
    }
    empty = pd.Series(dtype=float, name="Close")
    if data is None:
        report["error"] = "no data (None)"
        return empty, None, report
    if isinstance(data, pd.Series):
        close_raw, volume_raw = data, None
    elif isinstance(data, pd.DataFrame):
        if data.empty:
            report["error"] = "empty DataFrame (no rows returned)"
            return empty, None, report
        close_raw, err, tickers_found = _extract_field(data, "Close", ticker)
        report["tickers_found"] = [str(t) for t in tickers_found]
        if close_raw is None:
            report["error"] = err
            return empty, None, report
        volume_raw, _, _ = _extract_field(data, "Volume", ticker)
    else:
        report["error"] = f"unsupported data type: {type(data).__name__}"
        return empty, None, report

    report["n_input"] = int(len(close_raw))
    if len(close_raw) == 0:
        report["error"] = "empty price series (no rows returned)"
        return empty, None, report

    idx = pd.to_datetime(close_raw.index, errors="coerce")
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        idx = idx.tz_localize(None)  # keep wall date, drop tz
    frame = pd.DataFrame({
        "Close": pd.to_numeric(pd.Series(close_raw).to_numpy(), errors="coerce"),
    }, index=idx)
    if volume_raw is not None:
        # Align volume by position only if it shares the raw index;
        # yfinance Close/Volume always do. A mismatched length means we
        # cannot align honestly, so volume is dropped, not guessed.
        if len(volume_raw) == len(close_raw):
            frame["Volume"] = pd.to_numeric(
                pd.Series(volume_raw).to_numpy(), errors="coerce")
            report["volume_available"] = True
    bad_index = frame.index.isna()
    report["dropped_bad_index"] = int(bad_index.sum())
    frame = frame[~bad_index]
    frame.index = frame.index.normalize()
    frame = frame.sort_index(kind="stable")
    dup = frame.index.duplicated(keep="last")
    report["dropped_dup"] = report["dropped_duplicate_dates"] = int(dup.sum())
    frame = frame[~dup]

    close_vals = frame["Close"].to_numpy(dtype=float)
    is_nan = np.isnan(close_vals)
    is_inf = np.isinf(close_vals)
    is_nonpos = np.isfinite(close_vals) & (close_vals <= 0)
    report["dropped_nan"] = int(is_nan.sum())
    report["dropped_inf"] = int(is_inf.sum())
    report["dropped_nonpositive"] = int(is_nonpos.sum())
    report["dropped_invalid"] = int((is_nan | is_inf | is_nonpos).sum())
    frame = frame[~(is_nan | is_inf | is_nonpos)]

    close = frame["Close"].astype(float)
    close.name = "Close"
    volume = None
    if "Volume" in frame.columns:
        vol = frame["Volume"].astype(float)
        bad_vol = ~np.isfinite(vol.to_numpy(dtype=float)) | (vol.to_numpy(dtype=float) < 0)
        report["volume_invalid_set_nan"] = int(bad_vol.sum())
        vol = vol.mask(pd.Series(bad_vol, index=vol.index))
        vol.name = "Volume"
        volume = vol
    report["n_output"] = int(len(close))
    if len(close) == 0 and report["error"] is None:
        report["error"] = "no valid closes after cleaning"
    return close, volume, report


def _flagged_jumps(prices):
    """(flagged_dates, log_returns, robust_sigma, pct_zero_return).

    A day is flagged when |log return| > 0.35 OR it is more than 8
    robust (MAD-based) sigmas from the median log return. When MAD is
    0 (e.g. >50% zero-return days) the robust test is disabled rather
    than flagging every non-zero day; the 0.35 test still applies.
    pct_zero_return is a PERCENT (0-100) of return days, None if <1."""
    if prices is None or len(prices) < 2:
        return [], pd.Series(dtype=float), 0.0, None
    lr = np.log(prices / prices.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    if len(lr) == 0:
        return [], lr, 0.0, None
    pct_zero = float((lr == 0).mean() * 100.0)
    med = float(lr.median())
    mad = float((lr - med).abs().median())
    robust_sigma = 1.4826 * mad
    flag = lr.abs() > JUMP_LOGRET_THRESHOLD
    if robust_sigma > 0:
        flag = flag | ((lr - med).abs() > JUMP_ROBUST_SIGMA_THRESHOLD * robust_sigma)
    return list(lr.index[flag]), lr, robust_sigma, pct_zero


def _calendar_coverage(first, last):
    """calendar_coverage(day) from egx_calendar returns '' when the
    day's year has a holiday table, else a warning string. Check both
    window ends; return '' when fully covered, else the warning(s)."""
    if first is None or last is None:
        return None
    try:
        warnings_ = []
        for day in (first, last):
            msg = calendar_coverage(day)
            if msg and msg not in warnings_:
                warnings_.append(str(msg))
        return " ".join(warnings_)
    except Exception:
        return None


def data_quality_summary(prices, volume=None, as_of=None,
                         source=DATA_SOURCE, adjusted=True):
    """Pure data-quality dict for a cleaned close series (no Streamlit).

    as_of: date the staleness age is measured against; defaults to
    today in Cairo. For a deliberately historical window pass the
    window end, or every old series will (correctly, vs today) read
    as stale. Percents are 0-100. Dates are ISO strings (JSON-safe);
    flagged_jump_dates likewise. last_close_age_trading_days counts
    EGX trading days after the last close up to as_of (clamped at 0);
    stale = age > 3. pct_zero_volume is None when there is no usable
    volume. Empty input returns the same keys with None/0 values."""
    as_of_ts = _as_date(as_of) if as_of is not None else _cairo_today()
    summary = {
        "source": source, "adjusted": bool(adjusted),
        "first_date": None, "last_date": None, "n_obs": 0,
        "last_close": None, "as_of": as_of_ts.date().isoformat(),
        "last_close_age_trading_days": None, "stale": False,
        "pct_zero_return": None, "pct_zero_volume": None,
        "flagged_jumps": 0, "flagged_jump_dates": [],
        "big_gaps": 0, "calendar_coverage": None,
        "survivorship_note": SURVIVORSHIP_NOTE,
        "price_limit_note": PRICE_LIMIT_NOTE,
    }
    if prices is None or len(prices) == 0:
        return summary
    prices = prices.sort_index()
    first, last = _as_date(prices.index[0]), _as_date(prices.index[-1])
    summary.update({
        "first_date": first.date().isoformat(),
        "last_date": last.date().isoformat(),
        "n_obs": int(len(prices)),
        "last_close": float(prices.iloc[-1]),
        "calendar_coverage": _calendar_coverage(first, last),
    })
    try:
        age = int(egx_trading_days_between(last, as_of_ts))
    except Exception:
        age = None
    if age is not None:
        age = max(age, 0)
        summary["last_close_age_trading_days"] = age
        summary["stale"] = bool(age > STALE_TRADING_DAYS)
    flagged, _lr, _rs, pct_zero = _flagged_jumps(prices)
    summary["pct_zero_return"] = pct_zero
    summary["flagged_jumps"] = int(len(flagged))
    summary["flagged_jump_dates"] = [
        _as_date(d).date().isoformat() for d in flagged]
    if len(prices) > 1:
        gaps = prices.index.to_series().diff().dt.days.dropna()
        summary["big_gaps"] = int((gaps > 10).sum())
    if volume is not None and len(volume) > 0:
        vol = volume.reindex(prices.index).dropna()
        if len(vol) > 0:
            summary["pct_zero_volume"] = float((vol == 0).mean() * 100.0)
    return summary


def render_data_banner(prices, ticker, volume=None, metadata=None):
    """Streamlit data-provenance banner; pages call this right after
    loading. Shows source/adjusted-close, window, last day, n and
    zero-return %; a hard stale warning when the last close is more
    than 3 EGX trading days old; flagged-jump and calendar-coverage
    warnings when applicable; survivorship + price-limit captions
    always. Never crashes on empty data. Returns the
    data_quality_summary dict it rendered from."""
    metadata = metadata or {}
    if volume is None:
        volume = metadata.get("volume")
    # Historical loads measure staleness against their requested end,
    # live loads against today in Cairo (data_quality_summary default).
    as_of = metadata.get("quality_as_of")
    quality = data_quality_summary(
        prices, volume=volume, as_of=as_of,
        source=metadata.get("source", DATA_SOURCE),
        adjusted=metadata.get("adjusted", True))
    if metadata.get("error"):
        st.error(f"Data error for {ticker}: {metadata['error']}")
    if prices is None or len(prices) == 0:
        st.error(f"No price data for {ticker} — nothing to forecast from. "
                 f"Check the ticker and date range, then retry.")
        st.caption(f"Source: {quality['source']} (adjusted close). "
                   f"{SURVIVORSHIP_NOTE}")
        return quality
    pct_zero = quality["pct_zero_return"]
    pct_zero_txt = f"{pct_zero:.1f}%" if pct_zero is not None else "n/a"
    st.caption(
        f"{ticker} · {quality['source']} adjusted close · "
        f"{quality['first_date']} → {quality['last_date']} · "
        f"{quality['n_obs']} observations · zero-return days {pct_zero_txt}"
        + (f" · zero-volume days {quality['pct_zero_volume']:.1f}%"
           if quality["pct_zero_volume"] is not None else ""))
    if quality["stale"]:
        st.warning(
            f"⚠ STALE DATA: last close is {quality['last_date']}, "
            f"{quality['last_close_age_trading_days']} EGX trading days "
            f"before {quality['as_of']}. This ticker may be halted, "
            f"thinly traded or delisted — forecasts start from an old "
            f"price and must be treated with extra caution.")
    if quality["flagged_jumps"]:
        dates = ", ".join(quality["flagged_jump_dates"][:5])
        more = ("…" if quality["flagged_jumps"] > 5 else "")
        st.warning(
            f"{quality['flagged_jumps']} flagged jump day(s) "
            f"(|log return| > {JUMP_LOGRET_THRESHOLD} or "
            f">{JUMP_ROBUST_SIGMA_THRESHOLD:g} robust sigmas): {dates}{more}. "
            f"Kept in the data, not deleted — check for halts, price-limit "
            f"hits, corporate actions or data errors.")
    cov = quality.get("calendar_coverage")
    if isinstance(cov, dict):
        cov_msg = cov.get("warning") or cov.get("message") or cov.get("note")
        uncovered = (cov.get("covered") is False
                     or cov.get("complete") is False
                     or cov.get("within_coverage") is False)
        if uncovered or cov_msg:
            st.warning(str(cov_msg or
                           "Price window extends beyond the EGX holiday "
                           "calendar's coverage; trading-day counts there "
                           "use the Sun–Thu weekday rule only."))
    elif isinstance(cov, str) and cov:
        # egx_calendar.calendar_coverage returns '' when covered, else
        # the warning text itself.
        st.warning(cov)
    st.caption(SURVIVORSHIP_NOTE)
    st.caption(PRICE_LIMIT_NOTE)
    return quality


@st.cache_data(ttl=3600, show_spinner=False)
def _probe_working_tickers():
    """Cached probe of which EGX30 tickers Yahoo currently returns data
    for (one multi-ticker download; sequential fallback only if that
    fails outright). Returns (working_list, status_str). All-fail
    returns ([], clear status) — the old code returned ALL tickers on
    total failure, which presented a dead feed as a full universe."""
    tickers = list(EGX30.keys())
    working = []
    try:
        data = yf.download(tickers, period="1mo", progress=False,
                           auto_adjust=True, group_by="ticker", threads=False)
        if data is not None and not data.empty:
            for t in tickers:
                close, _vol, _rep = clean_price_data(data, ticker=t)
                if len(close) >= 5:
                    working.append(t)
    except Exception:
        working = []
    if not working:
        # Multi-ticker route produced nothing: try one-by-one before
        # declaring the feed dead (a single bad symbol can poison a
        # bulk request).
        for t in tickers:
            try:
                d = yf.download(t, period="1mo", progress=False,
                                auto_adjust=True, threads=False)
                close, _vol, _rep = clean_price_data(d, ticker=t)
                if len(close) >= 5:
                    working.append(t)
            except Exception:
                continue
    if not working:
        return [], (f"No EGX30 tickers returned data from {DATA_SOURCE} — "
                    f"check the connection/feed. No tickers are assumed "
                    f"working.")
    if len(working) == len(tickers):
        return working, (f"All {len(tickers)} EGX30 tickers returned data "
                         f"from {DATA_SOURCE} (last month).")
    missing = [t for t in tickers if t not in working]
    return working, (f"{len(working)}/{len(tickers)} EGX30 tickers returned "
                     f"data from {DATA_SOURCE}; no recent data for: "
                     f"{', '.join(missing)}.")


def get_working_tickers_status():
    """(working_tickers, status_str) — see _probe_working_tickers.
    working_tickers may legitimately be [] when the feed is down;
    pages must show status_str instead of assuming a full universe."""
    working, status = _probe_working_tickers()
    return list(working), status


def get_working_tickers():
    """Compat wrapper: working ticker list only (may be empty)."""
    return get_working_tickers_status()[0]


@st.cache_data(ttl=1800, show_spinner=False)
def _load_data_cached(ticker, start_iso, end_iso, live):
    """Cached fetch+clean. start/end are ISO dates, end INCLUSIVE.
    Returns (close, volume_or_None, metadata) — metadata['volume'] is
    the same volume Series, for callers that only keep the dict."""
    start_ts, end_ts = _as_date(start_iso), _as_date(end_iso)
    metadata = {
        "source": DATA_SOURCE, "adjusted": True, "ticker": ticker,
        "requested_start": start_iso, "requested_end": end_iso,
        "live": bool(live), "error": None,
        "download_start": start_iso,
        # yfinance end is EXCLUSIVE: +1 day makes requested end inclusive.
        "download_end_exclusive": (end_ts + pd.Timedelta(days=1)).date().isoformat(),
        "n_obs": 0, "first_date": None, "last_date": None,
        "n_clipped_outside_window": 0,
        "cleaning_report": None, "volume": None,
        "survivorship_note": SURVIVORSHIP_NOTE,
        "survivorship_caveat": SURVIVORSHIP_NOTE,
        "price_limit_note": PRICE_LIMIT_NOTE,
        # Staleness is judged vs today for live loads, vs the requested
        # end for historical ones (an old window is not "stale", it is
        # the window that was asked for).
        "quality_as_of": (_cairo_today().date().isoformat() if live
                          else end_iso),
        "quality": None,
    }
    empty = pd.Series(dtype=float, name="Close")
    if start_ts is None or end_ts is None or start_ts > end_ts:
        metadata["error"] = (f"invalid date range: start={start_iso}, "
                             f"end={end_iso}")
        metadata["quality"] = data_quality_summary(
            empty, as_of=metadata["quality_as_of"])
        return empty, None, metadata
    try:
        data = yf.download(ticker, start=start_iso,
                           end=metadata["download_end_exclusive"],
                           auto_adjust=True, progress=False, threads=False)
    except Exception as exc:
        metadata["error"] = f"{DATA_SOURCE} download failed: {exc}"
        metadata["quality"] = data_quality_summary(
            empty, as_of=metadata["quality_as_of"])
        return empty, None, metadata
    if data is None or (hasattr(data, "empty") and data.empty):
        metadata["error"] = (f"{DATA_SOURCE} returned no rows for {ticker} "
                             f"({start_iso} to {end_iso} inclusive)")
        metadata["quality"] = data_quality_summary(
            empty, as_of=metadata["quality_as_of"])
        return empty, None, metadata
    close, volume, report = clean_price_data(data, ticker=ticker)
    metadata["cleaning_report"] = report
    for key in ("dropped_dup", "dropped_invalid", "dropped_nan",
                "dropped_inf", "dropped_nonpositive", "dropped_bad_index"):
        metadata[key] = report[key]
    if report["error"] and len(close) == 0:
        metadata["error"] = f"cleaning failed for {ticker}: {report['error']}"
    # Hard-clip to the requested inclusive window: whatever Yahoo (or a
    # future-dated row) returns, nothing outside [start, end] leaks in.
    if len(close):
        inside = (close.index >= start_ts) & (close.index <= end_ts)
        metadata["n_clipped_outside_window"] = int((~inside).sum())
        close = close[inside]
        if volume is not None:
            volume = volume.reindex(close.index)
    metadata["volume"] = volume
    metadata["n_obs"] = int(len(close))
    if len(close):
        metadata["first_date"] = close.index[0].date().isoformat()
        metadata["last_date"] = close.index[-1].date().isoformat()
    elif metadata["error"] is None:
        metadata["error"] = (f"no valid closes for {ticker} in "
                             f"{start_iso} to {end_iso} inclusive")
    metadata["quality"] = data_quality_summary(
        close, volume=volume, as_of=metadata["quality_as_of"])
    metadata["calendar_coverage"] = metadata["quality"]["calendar_coverage"]
    return close, volume, metadata


def load_data_with_metadata(ticker, start, end, live=False):
    """Load adjusted closes with full provenance.

    end is INCLUSIVE (the bar dated `end` is included when it exists).
    live=True additionally caps end at today in Cairo. Returns
    (close, metadata): close is a float Series (empty on failure —
    never raises for feed problems); metadata keys: source ('Yahoo
    Finance'), adjusted (True), ticker, requested_start/requested_end
    (ISO, end after any live cap), original_requested_end, live,
    end_capped, download_start, download_end_exclusive, n_obs,
    first_date, last_date, n_clipped_outside_window, cleaning_report
    (see clean_price_data) plus dropped_* counts copied to top level,
    volume (Series or None), quality (data_quality_summary dict),
    quality_as_of, calendar_coverage, survivorship_note/caveat,
    price_limit_note, error (None or message)."""
    start_ts, end_ts = _as_date(start), _as_date(end)
    original_end = end_ts
    end_capped = False
    if live and end_ts is not None:
        today = _cairo_today()
        if end_ts > today:
            end_ts, end_capped = today, True
    if start_ts is None or end_ts is None:
        empty = pd.Series(dtype=float, name="Close")
        metadata = {
            "source": DATA_SOURCE, "adjusted": True, "ticker": ticker,
            "requested_start": str(start), "requested_end": str(end),
            "original_requested_end": str(end), "live": bool(live),
            "end_capped": False, "n_obs": 0, "volume": None,
            "cleaning_report": None,
            "survivorship_note": SURVIVORSHIP_NOTE,
            "survivorship_caveat": SURVIVORSHIP_NOTE,
            "price_limit_note": PRICE_LIMIT_NOTE,
            "error": f"unparseable date(s): start={start!r}, end={end!r}",
            "quality": data_quality_summary(empty),
        }
        return empty, metadata
    close, _volume, metadata = _load_data_cached(
        ticker, start_ts.date().isoformat(), end_ts.date().isoformat(),
        bool(live))
    # Copy before annotating: the cached dict must not accumulate
    # per-call annotations across calls.
    metadata = dict(metadata)
    metadata["original_requested_end"] = original_end.date().isoformat()
    metadata["end_capped"] = end_capped
    return close, metadata


def load_data(ticker, start, end, live=False):
    """Compat wrapper returning the close Series only (empty on
    failure). A small provenance subset is attached as
    series.attrs['metadata'] (source/adjusted/ticker/window/n/error);
    the full dict is available from load_data_with_metadata. The
    subset is plain JSON-ish data, verified not to break st.cache_data
    hashing of the series (tests/test_phase_e_data.py)."""
    close, metadata = load_data_with_metadata(ticker, start, end, live=live)
    close = close.copy()
    try:
        close.attrs["metadata"] = {
            k: metadata.get(k) for k in (
                "source", "adjusted", "ticker", "requested_start",
                "requested_end", "live", "n_obs", "first_date",
                "last_date", "error")
        }
    except Exception:
        pass
    return close


# ─────────────────────────────────────────────
# DATA VALIDATION
# ─────────────────────────────────────────────
# Per-model minimum history. Below MODEL_MIN_DATA a model either can't fit
# meaningfully (GARCH/ARIMA need enough points for the optimizer to be stable)
# or its calibration reduces to noise (jump-diffusion needs enough tail events
# to estimate a jump rate at all). These are surfaced to the user rather than
# just silently producing a number.
MODEL_MIN_DATA = {
    "GBM": 60, "GARCH": 100, "Jump-Diffusion": 60, "ARIMA": 80, "Heston": 60,
    "Regime-Switching": 250,
}
GLOBAL_MIN_DATA = 60

def validate_price_data(prices, requested_models=None, min_length=GLOBAL_MIN_DATA,
                        as_of=None):
    """Returns (is_usable, errors, warnings). Signature/return unchanged
    from before Phase E except the optional as_of.

    errors   — hard stops; caller should refuse to run.
    warnings — the data is usable but has a known limitation the user should see
               (e.g. thin history, stale last print, a large gap suggesting a
               trading halt or delisting window, flagged jumps, many
               zero-return days). Flagged data is warned about, never deleted.
    min_length — override the global floor (e.g. the Analysis page, which does
                 no model fitting, uses a lower bar than the Forecast page).
    as_of    — date staleness is measured against (default: today in
               Cairo). Pass the requested window end for deliberately
               historical loads so they are not flagged stale vs today.
    """
    errors, warnings_ = [], []

    if prices is None or len(prices) == 0:
        return False, ["No price data returned for this ticker/date range."], []

    n = len(prices)
    if n < min_length:
        errors.append(f"Only {n} trading days of data — need at least {min_length}. "
                       f"Try a wider date range or a different ticker.")
        return False, errors, warnings_

    # Staleness (Phase E): measured in EGX TRADING days, not calendar
    # days — a Sun-Thu market plus holidays makes calendar age mislead
    # (a normal Fri/Sat weekend is already 2 calendar days). More than
    # STALE_TRADING_DAYS (3) trading days since the last close warns;
    # the old >10-calendar-day signal is kept as supporting info.
    as_of_ts = _as_date(as_of) if as_of is not None else _cairo_today()
    last_ts = _as_date(prices.index[-1])
    last_gap_days = (as_of_ts - last_ts).days if last_ts is not None else 0
    age_trading = None
    if last_ts is not None:
        try:
            age_trading = max(int(egx_trading_days_between(last_ts, as_of_ts)), 0)
        except Exception:
            age_trading = None
    if age_trading is not None and age_trading > STALE_TRADING_DAYS:
        warnings_.append(f"STALE DATA: last available price is {last_ts.date()}, "
                          f"{age_trading} EGX trading days before {as_of_ts.date()} "
                          f"({last_gap_days} calendar days) — this ticker may be "
                          f"thinly traded, suspended, or delisted. Forecasts are "
                          f"still computed, but treat them with extra caution.")
    elif last_gap_days > 10:
        warnings_.append(f"Last available price is {last_gap_days} calendar days old "
                          f"({last_ts.date() if last_ts is not None else prices.index[-1]}) "
                          f"but within {STALE_TRADING_DAYS} EGX trading days of "
                          f"{as_of_ts.date()} (long holiday/weekend stretch).")

    # Large internal gaps (missing weeks of trading inside the series) —
    # EGX trades Sun–Thu, so gaps up to ~4 calendar days are normal; anything
    # much larger than that repeatedly suggests halts.
    gaps = prices.index.to_series().diff().dt.days.dropna()
    big_gaps = int((gaps > 10).sum())
    if big_gaps > 0:
        warnings_.append(f"{big_gaps} gap(s) longer than 10 calendar days found in the price history "
                          f"(possible trading halts). Model calibration still runs on what's available.")

    # Zero/near-zero variance data breaks return-based calibration in practice
    # even though the code has numerical floors to avoid a hard crash.
    lr = np.log(prices / prices.shift(1)).dropna()
    if len(lr) > 5 and float(lr.std()) < 1e-6:
        warnings_.append("Price series is essentially flat (near-zero volatility) — "
                          "risk/vol-based outputs (VaR, Sharpe, GARCH/Heston) will be degenerate.")

    # Phase E data-quality flags: reported, never deleted. A flagged
    # jump (|log return| > 0.35 or >8 robust MAD sigmas) may be a halt
    # reopening, price-limit sequence, corporate action or a Yahoo
    # error — the user/model must see it, not have it silently removed.
    flagged, _lr, _robust_sigma, pct_zero = _flagged_jumps(prices)
    if flagged:
        dates = ", ".join(_as_date(d).date().isoformat() for d in flagged[:5])
        more = "…" if len(flagged) > 5 else ""
        warnings_.append(f"{len(flagged)} flagged jump day(s) in the price history "
                          f"(|log return| > {JUMP_LOGRET_THRESHOLD} or "
                          f">{JUMP_ROBUST_SIGMA_THRESHOLD:g} robust sigmas): "
                          f"{dates}{more}. Kept in the data — possible halts, "
                          f"price-limit hits, corporate actions or data errors.")
    if pct_zero is not None and pct_zero > ZERO_RETURN_WARN_PCT:
        warnings_.append(f"{pct_zero:.1f}% of days have a zero return "
                          f"(> {ZERO_RETURN_WARN_PCT:g}% threshold) — thin trading "
                          f"or stale prints; volatility and coverage estimates "
                          f"will be understated.")

    if requested_models:
        for m in requested_models:
            min_needed = MODEL_MIN_DATA.get(m, GLOBAL_MIN_DATA)
            if n < min_needed:
                warnings_.append(f"{m} prefers at least {min_needed} trading days (have {n}) — "
                                  f"it will still run but may silently fall back to a simpler model "
                                  f"internally (e.g. GARCH → GBM) rather than fail outright.")

    return True, errors, warnings_

# ─────────────────────────────────────────────
# REGIME DETECTION
# ─────────────────────────────────────────────
def detect_regime(log_returns):
    """Heuristic bull/bear/neutral classifier based on the sign of weighted
    21/63/252-day mean returns. This is NOT a statistically fitted regime model
    (no Hidden Markov Model, no Markov-switching, no MLE) — it's a defensible,
    transparent simplification, and should be read as such rather than as a
    rigorously estimated regime probability."""
    n = len(log_returns)
    # NOTE: 252 below is a LOOKBACK WINDOW LENGTH (last ~1y of returns),
    # deliberately kept — it is not an annualisation factor (that is
    # TRADING_DAYS_YEAR=242 from egx_calendar).
    r21  = log_returns.iloc[-21:]  if n > 21  else log_returns
    r63  = log_returns.iloc[-63:]  if n > 63  else log_returns
    r252 = log_returns.iloc[-252:] if n > 252 else log_returns

    mu21, mu63, mu252 = r21.mean(), r63.mean(), r252.mean()
    sigma = float(r252.std() if n > 252 else log_returns.std())
    sigma = max(sigma, 1e-6)

    score = np.sign(mu21)*0.50 + np.sign(mu63)*0.30 + np.sign(mu252)*0.20

    mu_bull    = 0.40*mu21 + 0.35*mu63 + 0.25*mu252
    mu_bear    = 0.50*mu21 + 0.35*mu63 + 0.15*mu252
    mu_neutral = 0.15*mu21 + 0.35*mu63 + 0.50*mu252

    # Cap: daily drift cannot exceed ±0.5×daily-sigma. The old ±1.5σ cap
    # allowed ~3%/day drift at σ=2% — far beyond anything a mean of noisy
    # daily returns can support (Phase A tightening).
    cap = 0.5 * sigma
    mu_bull    = float(np.clip(mu_bull,    -cap, cap))
    mu_bear    = float(np.clip(mu_bear,    -cap, cap))
    mu_neutral = float(np.clip(mu_neutral, -cap, cap))

    if   score >  0.3: regime = "bull"
    elif score < -0.3: regime = "bear"
    else:              regime = "neutral"

    return regime, float(score), mu_bull, mu_bear, mu_neutral, sigma


def calibrate_drift(log_returns, inflation_daily, user_sentiment):
    """Returns the NOMINAL daily drift used to simulate the quoted EGP price path.

    DRIFT CONVENTION (Phase A, applies to every run_* model): mu is
    E[log return] per trading day. Simulators therefore add mu_t directly
    to the log-return — no Itô -0.5σ² subtraction anywhere (that term is
    only correct when mu is an arithmetic/price drift, which this estimator
    never produces). Before Phase A, GBM/Jump/Heston subtracted it and
    GARCH/ARIMA did not, creating a fake ~5-12%/yr spread between models.

    NOTE: inflation_daily is intentionally NOT subtracted here. A stock's simulated
    price must stay nominal — it's the number that would actually appear on a
    screen. Deflating it here would silently bake a real-terms adjustment into a
    quantity every caller treats as nominal. Real return (nominal minus inflation,
    pro-rated to the actual forecast horizon) is computed exactly once, downstream,
    where it's displayed — never inside the simulation itself. inflation_daily is
    kept as a parameter (unused for the drift) so the calibrate_drift/run_* call
    signature doesn't change and no caller silently breaks.
    """
    regime, score, mu_bull, mu_bear, mu_neutral, sigma = detect_regime(log_returns)

    if   regime == "bull":    mu_regime = mu_bull
    elif regime == "bear":    mu_regime = mu_bear
    else:                     mu_regime = mu_neutral

    # ── Drift shrinkage (Phase A) ──
    # mu_regime leans on a 21-day mean — mostly noise. Its effective sample
    # size is only ~60 days (sum of squared per-day weights of the nested
    # 21/63/252 windows ≈ 1/60), so SE(mu_regime) ≈ sigma/sqrt(60).
    # Shrink toward 0 by estimation uncertainty: t = mu_regime/SE,
    # w = t²/(t²+4) — the posterior-mean weight of a normal prior centred
    # at 0 with prior sd = 2 standard errors. |t|<1 (indistinguishable
    # from noise) keeps <20% of the raw drift; |t|=2 keeps 50%; a strong
    # consistent trend (|t|≥3) keeps ≥69%. Sign/regime are preserved.
    eff_n = min(60.0, max(len(log_returns) / 4.0, 5.0))
    se_mu = sigma / np.sqrt(eff_n)
    t_stat = mu_regime / se_mu if se_mu > 0 else 0.0
    shrink_w = t_stat ** 2 / (t_stat ** 2 + 4.0)
    mu_shrunk = shrink_w * mu_regime

    # Annualisation uses TRADING_DAYS_YEAR (EGX ~242), the single
    # constant from egx_calendar — not the 252-day lookback window above.
    sigma_annual  = sigma * np.sqrt(TRADING_DAYS_YEAR)
    sentiment_adj = float(np.clip(user_sentiment, -1.0, 1.0)) * (sigma_annual / TRADING_DAYS_YEAR)
    mu_final      = float(np.clip(mu_shrunk + sentiment_adj, -0.5 * sigma, 0.5 * sigma))
    return mu_final, sigma, regime, score

# ─────────────────────────────────────────────
# SHOCK ENGINE
# ─────────────────────────────────────────────
def apply_shocks(sims, shock_configs, horizon, S0, rng=None):
    """Applies a permanent level shift at the shock day, then an elevated-
    volatility decay window after it.

    rng: optional np.random.Generator. When provided, all randomness in this
    function is drawn from it instead of the global np.random state — this
    is what makes Baseline/Generic/Stock-Specific tracks comparable via
    Common Random Numbers (same seeded Generator per track, reset at the
    start of each track — see stress_engine.run_stressed_simulation). When
    omitted, behavior is unchanged (draws from global np.random, as before).

    Phase B config extensions (all optional; a config without them behaves
    EXACTLY as before, including RNG consumption):
      spread_days: the total log magnitude is applied evenly — multiply by
        exp(magnitude/spread_days) each day from the shock day for
        spread_days days, cumulative thereafter — instead of one instant
        gap. If the spread runs past the horizon only the elapsed fraction
        is applied within the horizon.
      jump_lambda / jump_mu / jump_sigma: extra Poisson jumps per day from
        the shock day through the end of the horizon (crisis jump intensity
        on top of the deterministic shift); each day's jump log-size is
        Normal(jump_mu, jump_sigma) summed over that day's jump count,
        applied cumulatively. Drawn after the volatility noise so the
        vol-noise draws stay aligned with non-jump configs under CRN.

    Magnitude clamp (Phase B): magnitude is clamped to >= log(0.05), i.e.
    a single shock's deterministic loss cannot exceed 95% (the stress
    layer already caps theta at 0.95; this is the last line of defence for
    hand-built configs). Positive magnitudes are untouched.

    NOTE on the volatility mechanism: each day in the decay window gets its
    own independent multiplicative noise draw applied directly to that day's
    simulated price level, rather than a persistent, autocorrelated
    volatility regime carried forward within each path (which is what a
    real elevated-vol period, e.g. GARCH-style clustering, would look like
    path-by-path). This still produces the intended effect for a Monte
    Carlo fan chart — wider cross-path dispersion on each affected day — but
    it's a simplification worth being explicit about rather than implying
    it's a full volatility-regime simulation.
    """
    if not shock_configs:
        return sims
    _rand = rng if rng is not None else np.random
    sims = sims.copy()
    n_paths = sims.shape[1]
    for cfg in shock_configs:
        day0  = max(0, min(int(cfg["day"]) - 1, horizon - 1))
        mag   = float(cfg["magnitude"])
        if not np.isfinite(mag):
            raise ValueError(f"shock magnitude must be finite, got {mag}")
        mag   = max(mag, np.log(0.05))  # deterministic loss capped at 95%
        vmult = float(cfg.get("volatility_multiplier", 1.5))
        decay = max(1, int(cfg.get("decay_days", 21)))
        spread = cfg.get("spread_days", None)
        if spread is None or int(spread) <= 1:
            # Legacy path: instant permanent shift (unchanged arithmetic).
            sims[day0:, :] *= np.exp(mag)
        else:
            spread = int(spread)
            elapsed = np.minimum(np.arange(1, horizon - day0 + 1), spread)
            sims[day0:, :] *= np.exp(mag * elapsed / spread)[:, None]
        if vmult > 1.0:
            for k in range(min(decay, horizon - day0 - 1)):
                t   = day0 + 1 + k
                amp = (vmult - 1.0) * np.exp(-3.0 * k / decay)
                # Cap daily shock-noise sd at 0.25 log: with a capped -95%
                # shock |mag|=3 and vol_mult>2 the uncapped sd exceeded
                # 3.0, sending paths to ~0 — dispersion, not annihilation.
                sims[t, :] *= np.exp(_rand.normal(0, min(abs(mag)*amp, 0.25), n_paths))
        jump_lambda = cfg.get("jump_lambda", None)
        if jump_lambda is not None and float(jump_lambda) > 0:
            jump_lambda = float(jump_lambda)
            jump_mu     = float(cfg.get("jump_mu", 0.0))
            jump_sigma  = float(cfg.get("jump_sigma", 0.0))
            if not np.isfinite(jump_lambda) or jump_sigma < 0:
                raise ValueError(f"invalid jump parameters: lambda={jump_lambda}, "
                                 f"mu={jump_mu}, sigma={jump_sigma}")
            n_days = horizon - day0
            n_jumps = _rand.poisson(jump_lambda, (n_days, n_paths))
            # Sum of n_jumps Normal(jump_mu, jump_sigma) draws, vectorised;
            # cumulative over days so each jump is a permanent level shift.
            jump_log = (jump_mu * n_jumps
                        + jump_sigma * np.sqrt(n_jumps)
                        * _rand.normal(0, 1, (n_days, n_paths)))
            sims[day0:, :] *= np.exp(np.cumsum(jump_log, axis=0))
    return sims

# ─────────────────────────────────────────────
# SIMULATION CORE
# ─────────────────────────────────────────────
def _summarize(sims, mu, sigma, S0, model_actual="unknown", status="OK",
               fallback_reason=None):
    """sigma passed in is the flat historical calibration input (sigma_calib) —
    kept for transparency, but the headline 'sigma' reported here is the REALIZED
    daily volatility of the actual simulated paths. Models like GARCH (vol
    clustering) and ARIMA (residual dynamics) can produce paths whose realized
    vol differs meaningfully from their calibration input; reporting the
    calibration input as "sigma" for every model made the Model Comparison tab
    and the Sharpe ratio silently identical in shape across all 5 models
    regardless of what each model actually simulated."""
    sims = np.clip(sims, S0 * 0.05, S0 * 15.0)

    # Realized daily log-return vol across all simulated paths (day 0 measured
    # against S0, the real last-known price — not synthetic).
    log_paths  = np.log(np.vstack([np.full((1, sims.shape[1]), S0), sims]))
    step_rets  = np.diff(log_paths, axis=0)
    sigma_real = float(np.std(step_rets))
    if not np.isfinite(sigma_real) or sigma_real <= 0:
        sigma_real = float(sigma)   # degenerate fallback (e.g. n_paths=1)

    # Phase B terminal tail / Monte Carlo error (full n_paths, not the
    # retained-path sample kept in "paths" below).
    terminal = sims[-1, :]
    n_term = terminal.size
    k_es = max(1, int(np.ceil(0.05 * n_term)))
    worst = np.partition(terminal, k_es - 1)[:k_es]
    # Expected shortfall of the loss (S0 - S_T)/S0 over the worst 5% of
    # terminal paths, in % of S0, floored at 0 (a worst-5% that still
    # gains on average is reported as 0% expected loss, not negative).
    terminal_es95_loss_pct = max(
        0.0, float(np.mean((S0 - worst) / S0) * 100.0)) if S0 > 0 else float("nan")
    mc_se_terminal_mean = (float(np.std(terminal, ddof=1) / np.sqrt(n_term))
                           if n_term > 1 else 0.0)

    return dict(
        mean        = sims.mean(axis=1),
        median      = np.percentile(sims, 50, axis=1),
        p5          = np.percentile(sims,  5, axis=1),
        p10         = np.percentile(sims, 10, axis=1),
        p25         = np.percentile(sims, 25, axis=1),
        p75         = np.percentile(sims, 75, axis=1),
        p90         = np.percentile(sims, 90, axis=1),
        p95         = np.percentile(sims, 95, axis=1),
        terminal_es95_loss_pct = terminal_es95_loss_pct,
        mc_se_terminal_mean    = mc_se_terminal_mean,
        # Phase C: retain up to RETAINED_PATHS paths (evenly spaced
        # subsample when n_paths is larger, so the retained set spans
        # the whole simulation) for pooled-mixture ensembling and
        # backtest CRPS. Display code slices the first 25.
        paths       = (sims if sims.shape[1] <= RETAINED_PATHS else
                       sims[:, np.linspace(0, sims.shape[1] - 1,
                                           RETAINED_PATHS).astype(int)]),
        S0          = float(S0),
        mu          = mu,
        sigma       = sigma_real,     # realized — what Model Comparison / Sharpe use
        sigma_calib = float(sigma),   # historical calibration input, kept for transparency
        prob_loss   = float((sims[-1, :] < S0).mean()),
        # Phase A: what actually ran, so a fallback can never masquerade
        # under the requested model's label in the UI/ensemble/report.
        model_actual    = model_actual,
        status          = status,
        fallback_reason = fallback_reason,
    )

def _decay_mu_array(mu, horizon):
    """Drift-decay: mu fades toward 0 by midpoint so long forecasts don't diverge."""
    lam   = np.log(2) / max(horizon / 2, 1)
    t_arr = np.arange(1, horizon + 1)
    return mu * np.exp(-lam * t_arr)

def _ewma_sigma(log_returns, lam=EWMA_LAMBDA):
    """RiskMetrics EWMA daily sigma: var_t = lam*var_{t-1} + (1-lam)*r^2,
    seeded with the sample variance. Reacts to the CURRENT vol state,
    unlike the flat 252-day sigma from calibrate_drift."""
    r = np.asarray(log_returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 20:
        return float(np.std(r)) if r.size else float("nan")
    var = float(np.var(r))
    for x in r:
        var = lam * var + (1.0 - lam) * float(x) ** 2
    return float(np.sqrt(max(var, 1e-12)))

def _blended_sigma(log_returns, sigma_252):
    """Phase D vol state for GBM/Jump: sqrt(0.5*EWMA_var + 0.5*sigma252^2).
    (sigma_252 = daily sigma over the 252-day lookback window — a window
    length, not annualisation; name kept for call-site stability.)
    Half current-state, half long-run — EWMA alone is jumpy, flat sigma
    alone ignores today's volatility. Returns (sigma_used, sigma_ewma)."""
    sigma_ewma = _ewma_sigma(log_returns)
    if not USE_EWMA_VOL_BLEND or not np.isfinite(sigma_ewma):
        return float(sigma_252), sigma_ewma
    return float(np.sqrt(0.5 * sigma_ewma ** 2 + 0.5 * float(sigma_252) ** 2)), sigma_ewma

def _gbm_paths(S0, mu, sigma, horizon, n_paths, rng=None):
    _rand = rng if rng is not None else np.random
    mu_t = _decay_mu_array(mu, horizon)
    # mu = E[log return] (see calibrate_drift) — no Itô -0.5σ² term.
    eps  = _rand.normal(0, 1, (horizon, n_paths))
    return S0 * np.exp(np.cumsum(mu_t[:, None] + sigma * eps, axis=0))

def run_gbm(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs, rng=None):
    """rng: optional np.random.Generator for Common-Random-Numbers alignment
    across stress tracks (see stress_engine.run_stressed_simulation). All
    existing callers that omit rng get the previous global-np.random
    behavior unchanged."""
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    sigma, sigma_ewma = _blended_sigma(lr, sigma)
    S0   = float(prices.iloc[-1])
    sims = _gbm_paths(S0, mu, sigma, horizon, n_paths, rng=rng)
    sims = apply_shocks(sims, shock_configs, horizon, S0, rng=rng)
    result = _summarize(sims, mu, sigma, S0, model_actual="GBM")
    result["sigma_ewma"] = sigma_ewma
    return result, regime

def _skewt_innovations(rng, n, eta, lam):
    """Standardised skew-Student-t draws (mean 0, variance 1) via the
    arch SkewStudent ppf on seeded uniforms — arch's own simulate()
    draws from global np.random, which would break seeded
    reproducibility, so we invert the CDF ourselves. eta = degrees of
    freedom (tail thickness), lam = skewness (-1, 1)."""
    if SkewStudent is None:
        raise RuntimeError("arch SkewStudent unavailable")
    eta = float(np.clip(eta, 2.05, 100.0))
    lam = float(np.clip(lam, -0.99, 0.99))
    u = rng.uniform(1e-9, 1.0 - 1e-9, int(n))
    return np.asarray(SkewStudent().ppf(u, [eta, lam]), dtype=float)

def _gjr_next_variance(omega, alpha, gamma, beta, sigma2, u):
    """GJR-GARCH(1,1,1) variance recursion (percent^2 units):
    sigma2' = omega + alpha*u^2 + gamma*u^2*I(u<0) + beta*sigma2.
    The gamma term is the leverage/asymmetry channel: a negative shock
    raises tomorrow's variance by (alpha+gamma)*u^2, a positive shock
    of the same size only alpha*u^2."""
    return np.maximum(omega + alpha * u ** 2
                      + gamma * (u < 0) * u ** 2 + beta * sigma2, 1e-8)

def _fit_garch_variant(lp, gjr_skewt):
    """Fit one GARCH variant; returns dict of params or raises."""
    if gjr_skewt:
        am = arch_model(lp, vol='GARCH', p=1, o=1, q=1,
                        mean='Constant', dist='skewt')
    else:
        am = arch_model(lp, vol='Garch', p=1, q=1,
                        mean='Constant', dist='Normal')
    res = am.fit(disp='off', show_warning=False)
    par = res.params
    out = dict(
        omega=max(float(par.get('omega', 0.01)), 1e-8),
        alpha=float(par.get('alpha[1]', 0.05)),
        gamma=float(par.get('gamma[1]', 0.0)) if gjr_skewt else 0.0,
        beta=float(par.get('beta[1]', 0.90)),
        eta=float(par.get('eta', np.nan)) if gjr_skewt else None,
        lam=float(par.get('lambda', np.nan)) if gjr_skewt else None,
        sigma2_0=max(float(res.conditional_volatility.iloc[-1]) ** 2, 1e-8),
        convergence_flag=int(getattr(res, "convergence_flag", 0) or 0),
    )
    if not all(np.isfinite(out[k]) for k in ("omega", "alpha", "gamma", "beta", "sigma2_0")):
        raise ValueError(f"non-finite GARCH parameters: {out}")
    if gjr_skewt and not (np.isfinite(out["eta"]) and np.isfinite(out["lam"])):
        raise ValueError("non-finite skew-t eta/lambda")
    return out

def run_garch(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs, rng=None):
    """Phase D: GJR-GARCH(1,1,1) with skew-Student-t innovations under
    the stable internal key "GARCH" (display: GJR-GARCH (skew-t)).

    Why: EGX returns are asymmetric (bad news raises volatility more
    than good news — the gamma term) and fat-tailed/skewed (skew-t eta
    + lambda instead of Normal). Paths start from the last filtered
    conditional variance; drift is the shared mu = E[log return]
    (fitted constant unused). Persistence for GJR is
    alpha + beta + gamma/2; >=1 is rescaled proportionally and flagged.

    Fallback chain, every step flagged in status/model_actual/
    fallback_reason: GJR-skewt -> GARCH-Normal -> GBM (ensemble-excluded
    when real GBM is present, Phase A rule)."""
    _rand = rng if rng is not None else np.random.default_rng()
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma_base, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    S0 = float(prices.iloc[-1])
    lp = lr * 100  # arch fits in percent units
    mu_arr = _decay_mu_array(mu, horizon)

    attempts = []
    if not ARCH_AVAILABLE:
        attempts.append("arch package not installed")
    elif len(lp) < 100:
        attempts.append(f"only {len(lp)} returns (GARCH needs >=100)")
    else:
        for gjr_skewt, label in ((True, "GJR-GARCH (skew-t)"),
                                 (False, "GARCH (Normal)")):
            try:
                fit = _fit_garch_variant(lp, gjr_skewt)
            except Exception as e:
                attempts.append(f"{label} fit failed: {type(e).__name__}: {e}")
                continue
            omega, alpha, gamma, beta = fit["omega"], fit["alpha"], fit["gamma"], fit["beta"]
            notes = []
            if fit["convergence_flag"] != 0:
                notes.append(f"optimizer convergence_flag={fit['convergence_flag']}")
            persistence = alpha + beta + gamma / 2.0
            if persistence >= 1.0:
                scale = 0.999 / persistence
                notes.append(f"persistence alpha+beta+gamma/2={persistence:.3f}>=1 rescaled to 0.999")
                alpha, beta, gamma = alpha * scale, beta * scale, gamma * scale
                persistence = 0.999
            alpha, beta = max(alpha, 0.0), max(beta, 0.0)
            sigma2 = np.full(n_paths, fit["sigma2_0"])
            log_price = np.full(n_paths, np.log(S0))
            sims = np.zeros((horizon, n_paths))
            for t in range(horizon):
                if gjr_skewt:
                    eps = _skewt_innovations(_rand, n_paths, fit["eta"], fit["lam"])
                else:
                    eps = _rand.normal(0, 1, n_paths)
                u_t = np.sqrt(sigma2) * eps              # percent units
                log_price = log_price + mu_arr[t] + u_t / 100.0
                sims[t, :] = np.exp(log_price)
                sigma2 = _gjr_next_variance(omega, alpha, gamma, beta, sigma2, u_t)
            sims = apply_shocks(sims, shock_configs, horizon, S0, rng=_rand)
            detail = (f"alpha={alpha:.3f} gamma={gamma:.3f} beta={beta:.3f} "
                      f"persistence={persistence:.3f}")
            if gjr_skewt:
                detail += f" eta={fit['eta']:.2f} lambda={fit['lam']:.3f}"
            if attempts:
                status = f"FALLBACK: ran {label} ({'; '.join(attempts)}); {detail}"
                fallback_reason = "; ".join(attempts)
            else:
                status = f"OK ({label}; {detail})"
                fallback_reason = None
            if notes:
                status += "; " + "; ".join(notes)
            result = _summarize(sims, mu, sigma_base, S0, model_actual=label,
                                status=status, fallback_reason=fallback_reason)
            result["garch_params"] = dict(alpha=alpha, gamma=gamma, beta=beta,
                                          omega=omega, eta=fit["eta"],
                                          lam=fit["lam"], persistence=persistence)
            return result, regime

    fallback_reason = "; ".join(attempts) or "GARCH unavailable"
    sims = _gbm_paths(S0, mu, sigma_base, horizon, n_paths, rng=_rand)
    sims = apply_shocks(sims, shock_configs, horizon, S0, rng=_rand)
    return _summarize(sims, mu, sigma_base, S0, model_actual="GBM",
                      status=f"FALLBACK: ran GBM instead of GARCH ({fallback_reason})",
                      fallback_reason=fallback_reason), regime

def _jump_paths(S0, mu, sigma_total, lam_j, mu_j, sig_j, horizon, n_paths, rng=None):
    """Merton-style jump-diffusion paths under mu = E[log return].

    Phase A: diffusion variance is what is LEFT of total variance after the
    jump component — sigma_diff^2 = max(sigma_total^2 - lam*(sig_j^2+mu_j^2),
    floor) — instead of adding jumps on top of total sigma (double-counted
    tail variance). Drift is mu_t - lam*mu_j so E[log return] = mu_t exactly.
    """
    _rand = rng if rng is not None else np.random
    var_diff = max(sigma_total ** 2 - lam_j * (sig_j ** 2 + mu_j ** 2),
                   (0.2 * sigma_total) ** 2)
    sigma_diff = float(np.sqrt(var_diff))
    mu_t = _decay_mu_array(mu, horizon) - lam_j * mu_j
    eps = _rand.normal(0, 1, (horizon, n_paths))
    n_jumps = _rand.poisson(lam_j, (horizon, n_paths))
    # Sum of n_jumps Normal(mu_j, sig_j) draws, vectorised.
    jsize = mu_j * n_jumps + sig_j * np.sqrt(n_jumps) * _rand.normal(0, 1, (horizon, n_paths))
    return S0 * np.exp(np.cumsum(mu_t[:, None] + sigma_diff * eps + jsize, axis=0))

def run_jump_diffusion(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs, rng=None):
    """rng: optional np.random.Generator — see run_gbm docstring.
    Uses the legacy fixed 2.5-sigma jump split for backward compatibility;
    for the robust MAD-based version, see run_jump_diffusion_calibrated().
    mu_j is the actual mean of detected jump returns (Phase A; previously
    forced to 0) and any fabricated fallback parameters are flagged."""
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    sigma, sigma_ewma = _blended_sigma(lr, sigma)
    S0  = float(prices.iloc[-1])

    gm    = float(lr.mean())
    gstd  = float(lr.std())
    jmask = np.abs(lr - gm) > 2.5 * gstd
    jr    = lr[jmask]
    if len(jr) > 2:
        lam_j, mu_j, sig_j = len(jr) / len(lr), float(jr.mean()), float(jr.std())
        status, fallback_reason = "OK", None
    else:
        lam_j, mu_j, sig_j = 0.02, 0.0, sigma * 0.8
        fallback_reason = f"only {len(jr)} returns beyond 2.5 sigma; using assumed lam=0.02, sigma_j=0.8*sigma"
        status = f"FALLBACK: {fallback_reason}"

    sims = _jump_paths(S0, mu, sigma, lam_j, mu_j, sig_j, horizon, n_paths, rng=rng)
    sims = apply_shocks(sims, shock_configs, horizon, S0, rng=rng)
    result = _summarize(sims, mu, sigma, S0, model_actual="Jump-Diffusion",
                        status=status, fallback_reason=fallback_reason)
    result["sigma_ewma"] = sigma_ewma
    return result, regime

ARIMA_CANDIDATE_ORDERS = [(0, 0, 0), (1, 0, 0), (0, 0, 1),
                          (1, 0, 1), (2, 0, 1), (1, 0, 2)]

def _aicc(aic, k, n):
    """Small-sample corrected AIC. k = estimated parameters."""
    if n - k - 1 <= 0:
        return float("inf")
    return float(aic + (2.0 * k ** 2 + 2.0 * k) / (n - k - 1))

def run_arima(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs, rng=None):
    """Phase D: ARIMA order selected by AICc over a small candidate set
    on log returns (last <=750 obs), instead of fixed (1,0,1).

    Dynamics are centred on the shared drift mu_t (mu = E[log return],
    Phase A convention; fitted constant unused), initial AR state from
    the last observed centred returns and MA state from the last fitted
    residuals (not zeros). Innovations are a seeded residual bootstrap
    (centred residuals, scaled by sqrt(n/(n-k)) for in-sample deflation)
    — it preserves the fat tails Normal innovations erase; Normal is
    used only if too few residuals exist. Selected order + AICc are in
    status/result. All-fits-fail -> white noise flagged as GBM."""
    _rand = rng if rng is not None else np.random.default_rng()
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    S0 = float(prices.iloc[-1])
    series = lr.iloc[-min(500, len(lr)):].values  # <=750 cap; 500 for backtest runtime
    n = len(series)

    best = None       # (aicc, order, fit)
    failures = []
    for order in ARIMA_CANDIDATE_ORDERS:
        try:
            f = ARIMA(series, order=order).fit()
            k = order[0] + order[2] + 2  # AR + MA + const + sigma2
            score = _aicc(float(f.aic), k, n)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = (score, order, f)
        except Exception as e:
            failures.append(f"{order}:{type(e).__name__}")

    if best is None:
        ar_params, ma_params = np.array([]), np.array([])
        resid_pool = np.array([])
        resid_std = sigma
        order, aicc = None, float("nan")
        model_actual = "GBM"
        fallback_reason = ("all ARIMA candidate fits failed ("
                           + ", ".join(failures) + "); simulated white-noise returns (= GBM)")
        status = f"FALLBACK: {fallback_reason}"
        last_resid = np.array([])
    else:
        aicc, order, f = best
        ar_params = np.asarray(f.arparams, dtype=float)
        ma_params = np.asarray(f.maparams, dtype=float)
        resid = np.asarray(f.resid, dtype=float)
        resid = resid[np.isfinite(resid)]
        k = order[0] + order[2] + 2
        scale = np.sqrt(n / max(n - k, 1))
        resid_pool = (resid - resid.mean()) * scale if resid.size >= 50 else np.array([])
        resid_std = float(np.std(resid) * scale) if resid.size else sigma
        last_resid = resid[-len(ma_params):] if len(ma_params) and resid.size >= len(ma_params) else np.zeros(len(ma_params))
        model_actual = f"ARIMA{order}"
        fallback_reason = None
        innov = "residual bootstrap" if resid_pool.size else "Normal innovations"
        status = (f"OK; selected ARIMA{order} by AICc={aicc:.1f} "
                  f"over {len(ARIMA_CANDIDATE_ORDERS)} candidates; {innov}")
        if failures:
            status += f"; failed candidates: {', '.join(failures)}"

    p, q = len(ar_params), len(ma_params)
    mu_t = _decay_mu_array(mu, horizon)
    arlags = np.tile((series[-p:] - mu) if p > 0 else np.zeros(0), (n_paths, 1)).astype(float)
    malags = np.tile(last_resid if q > 0 and len(last_resid) == q else np.zeros(q),
                     (n_paths, 1)).astype(float)
    log_price = np.full(n_paths, np.log(S0))
    sims = np.zeros((horizon, n_paths))
    for t in range(horizon):
        ar = arlags[:, ::-1] @ ar_params if p > 0 else 0.0
        ma = malags[:, ::-1] @ ma_params if q > 0 else 0.0
        if resid_pool.size:
            eps = _rand.choice(resid_pool, size=n_paths, replace=True)
        else:
            eps = _rand.normal(0, resid_std, n_paths)
        ret = mu_t[t] + ar + ma + eps
        log_price = log_price + ret
        sims[t, :] = np.exp(log_price)
        if p > 0:
            arlags = np.hstack([arlags[:, 1:], (ret - mu_t[t])[:, None]]) if p > 1 \
                else (ret - mu_t[t])[:, None]
        if q > 0:
            malags = np.hstack([malags[:, 1:], eps[:, None]]) if q > 1 else eps[:, None]

    sims = apply_shocks(sims, shock_configs, horizon, S0, rng=_rand)
    result = _summarize(sims, mu, sigma, S0, model_actual=model_actual,
                        status=status, fallback_reason=fallback_reason)
    result["arima_order"] = order
    result["arima_aicc"] = aicc
    return result, regime

def run_regime_switching(prices, horizon, n_paths, inflation_daily, user_sentiment,
                         shock_configs, rng=None):
    """Phase D 6th model: Hamilton 2-state Markov-switching regression
    (switching mean + variance) on log returns, last <=750 obs.

    Plain words: the market is assumed to be in one of two hidden
    states — calm (low variance) or turbulent (high variance) — and to
    switch between them with estimated probabilities. Paths simulate
    the state chain starting from today's filtered state probabilities,
    so a stock currently in a turbulent state forecasts wider, possibly
    negative-drift paths that can calm down (and vice versa) — dynamics
    no single-regime model here can produce.

    Regime means are noisy, so each regime's drift deviation from the
    shared shrunk mu is quartered (75% shrinkage toward mu, capped at
    +-0.5 sigma) before simulation; regime sigmas come from fitted
    variances. States are labelled by variance (calm/turbulent) to
    avoid label-switch confusion. Any failure -> GBM, flagged in
    status/model_actual/fallback_reason and ensemble-excluded when real
    GBM is present. Never silent."""
    _rand = rng if rng is not None else np.random.default_rng()
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma_base, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    S0 = float(prices.iloc[-1])

    def _fallback(reason):
        sims = _gbm_paths(S0, mu, sigma_base, horizon, n_paths, rng=_rand)
        sims = apply_shocks(sims, shock_configs, horizon, S0, rng=_rand)
        return _summarize(
            sims, mu, sigma_base, S0, model_actual="GBM",
            status=f"FALLBACK: ran GBM instead of Regime-Switching ({reason})",
            fallback_reason=reason), regime

    if not MARKOV_AVAILABLE:
        return _fallback("statsmodels MarkovRegression unavailable")
    series = lr.iloc[-min(750, len(lr)):]
    if len(series) < 250:
        return _fallback(f"only {len(series)} returns (Regime-Switching needs >=250)")

    try:
        # Percent units for optimizer conditioning.
        mod = MarkovRegression(series.values * 100.0, k_regimes=2,
                               trend='c', switching_variance=True)
        res = mod.fit(maxiter=100, disp=False)
        par = res.params
        if hasattr(par, "keys"):
            means_pct = np.array([float(par["const[0]"]), float(par["const[1]"])])
            vars_pct = np.array([float(par["sigma2[0]"]), float(par["sigma2[1]"])])
        else:
            # ndarray input -> params order [p00, p10, const0, const1, s2_0, s2_1]
            par = np.asarray(par, dtype=float)
            means_pct = par[2:4].copy()
            vars_pct = par[4:6].copy()
        # regime_transition[dest, origin, 0] -> rows=origin after transpose
        trans = np.asarray(res.regime_transition, dtype=float)[:, :, 0].T
        filt = np.asarray(res.filtered_marginal_probabilities, dtype=float)[-1]
        if not (np.all(np.isfinite(means_pct)) and np.all(np.isfinite(vars_pct))
                and np.all(vars_pct > 0) and np.all(np.isfinite(trans))
                and np.all(np.isfinite(filt))):
            raise ValueError("non-finite regime parameters")
        trans = np.clip(trans, 0.0, 1.0)
        trans = trans / trans.sum(axis=1, keepdims=True)
        filt = np.clip(filt, 0.0, 1.0)
        filt = filt / filt.sum()
    except Exception as e:
        return _fallback(f"Markov-switching fit failed: {type(e).__name__}: {e}")

    order = np.argsort(vars_pct)          # 0=calm, 1=turbulent
    means = means_pct[order] / 100.0
    sigmas = np.sqrt(vars_pct[order]) / 100.0
    trans = trans[np.ix_(order, order)]
    filt = filt[order]
    # 50% shrinkage of regime drift deviation toward shared mu, capped.
    dev = np.clip(0.25 * (means - mu), -0.5 * sigma_base, 0.5 * sigma_base)
    mu_t = _decay_mu_array(mu, horizon)

    state = (_rand.uniform(size=n_paths) >= filt[0]).astype(int)
    log_price = np.full(n_paths, np.log(S0))
    sims = np.zeros((horizon, n_paths))
    for t in range(horizon):
        eps = _rand.normal(0, 1, n_paths)
        ret = mu_t[t] + dev[state] + sigmas[state] * eps
        log_price = log_price + ret
        sims[t, :] = np.exp(log_price)
        # transition to next day's state
        u = _rand.uniform(size=n_paths)
        stay = np.where(state == 0, trans[0, 0], trans[1, 1])
        state = np.where(u < stay, state, 1 - state)

    sims = apply_shocks(sims, shock_configs, horizon, S0, rng=_rand)
    sep = float(sigmas[1] / sigmas[0]) if sigmas[0] > 0 else float("nan")
    notes = []
    if sep < 1.3:
        notes.append(f"weak regime separation (turbulent/calm sigma={sep:.2f}x)")
    status = (f"OK (2-state Markov-switching; calm sigma={sigmas[0]*100:.2f}%/d "
              f"P(stay)={trans[0,0]:.3f}, turbulent sigma={sigmas[1]*100:.2f}%/d "
              f"P(stay)={trans[1,1]:.3f}, filtered P(turbulent)={filt[1]:.2f}, "
              f"regime drift deviations shrunk 75% toward shared mu)")
    if notes:
        status += "; " + "; ".join(notes)
    result = _summarize(sims, mu, sigma_base, S0,
                        model_actual="Regime-Switching", status=status)
    result["regime_switching"] = dict(
        calm_sigma=float(sigmas[0]), turbulent_sigma=float(sigmas[1]),
        calm_mu_raw=float(means[0]), turbulent_mu_raw=float(means[1]),
        transition=trans.tolist(), filtered_probs=filt.tolist(),
        separation=sep)
    return result, regime

def run_heston(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs, rng=None):
    """Heston stochastic volatility, full-truncation Euler, DAILY units
    (kappa per day, theta/v0 daily variance, xi per sqrt(day); dt = 1 day).
    Legacy heuristic parameters (kappa=3/252 per day, rho=-0.6); for
    historically estimated parameters see run_heston_calibrated().
    mu = E[log return], so no -0.5*v term (Phase A)."""
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    var_series = (lr ** 2).rolling(21).mean().dropna()
    v0    = float(var_series.iloc[-1]) if len(var_series) else sigma ** 2
    theta = float(lr.var())
    # kappa=3/252 per day is a legacy daily-rate convention (mean
    # reversion ~3/yr on a 252-day convention), kept as-is: it is a
    # model parameter, not a vol annualisation, so TRADING_DAYS_YEAR
    # does not apply here.
    kappa = 3.0 / 252.0
    # xi: dv ≈ xi*sqrt(v)*z  =>  xi ≈ std(diff(v)) / sqrt(theta)  (daily units)
    if len(var_series) > 5 and theta > 0:
        xi = float(var_series.diff().dropna().std() / np.sqrt(theta))
    else:
        xi = 0.1
    rho = -0.6
    return _run_heston_core(prices, horizon, n_paths, inflation_daily, user_sentiment,
                            shock_configs, kappa=kappa, theta=theta, xi=max(xi, 1e-8),
                            rho=rho, v0=v0, rng=rng,
                            model_actual="Heston",
                            status_prefix="OK (legacy heuristic Heston parameters)")

def _run_heston_core(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs,
                      kappa, theta, xi, rho, v0, rng=None,
                      model_actual="Heston", status_prefix="OK"):
    """Shared Heston Euler core in DAILY units: kappa is per trading day,
    theta/v0 are daily variances, xi is per sqrt(day), one step = 1 day.
    (Before Phase A, calibrated kappa was annualised x252 while theta/v0
    stayed daily — dimensionally inconsistent.) Invalid parameters raise
    ValueError; xi is capped to satisfy the Feller condition
    2*kappa*theta > xi^2, with the cap flagged in status."""
    for name, val in (("kappa", kappa), ("theta", theta), ("xi", xi), ("rho", rho), ("v0", v0)):
        if not np.isfinite(val):
            raise ValueError(f"Heston {name} is not finite: {val}")
    if not (0 < kappa <= 1.0):
        raise ValueError(f"Heston kappa (per day) out of bounds (0,1]: {kappa}")
    if theta <= 0 or v0 < 0:
        raise ValueError(f"Heston theta/v0 must be positive: theta={theta}, v0={v0}")
    if xi < 0 or not (-1.0 <= rho <= 1.0):
        raise ValueError(f"Heston xi/rho out of bounds: xi={xi}, rho={rho}")
    notes = []
    xi_max = float(np.sqrt(2.0 * kappa * theta)) * 0.99
    if xi > xi_max:
        notes.append(f"xi capped {xi:.4g}->{xi_max:.4g} to satisfy Feller 2*kappa*theta>xi^2")
        xi = xi_max

    _rand = rng if rng is not None else np.random
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    S0 = float(prices.iloc[-1])
    mu_t = _decay_mu_array(mu, horizon)

    sims = np.zeros((horizon, n_paths))
    log_price = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, max(v0, 1e-8), dtype=float)
    for t in range(horizon):
        z1 = _rand.normal(0, 1, n_paths)
        z2 = _rand.normal(0, 1, n_paths)
        w2 = rho * z1 + np.sqrt(max(1 - rho ** 2, 1e-8)) * z2
        v_pos = np.maximum(v, 0.0)                      # full truncation
        # mu = E[log return] — no -0.5*v_pos term (Phase A).
        log_price = log_price + mu_t[t] + np.sqrt(v_pos) * z1
        sims[t, :] = np.exp(log_price)
        v = v + kappa * (theta - v_pos) + xi * np.sqrt(v_pos) * w2

    sims = apply_shocks(sims, shock_configs, horizon, S0, rng=rng)
    status = status_prefix + ("; " + "; ".join(notes) if notes else "")
    return _summarize(sims, mu, np.sqrt(theta), S0, model_actual=model_actual,
                      status=status), regime

def run_heston_calibrated(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs, rng=None):
    """Historically Estimated Heston (diagnostics.calibrate_heston_historical,
    daily units). Falls back to legacy heuristic Heston if calibration fails
    or yields invalid parameters — flagged in status/fallback_reason and
    'heston_calibration_status'; no fabricated parameters are substituted."""
    def _legacy(reason):
        result, regime = run_heston(prices, horizon, n_paths, inflation_daily, user_sentiment,
                                     shock_configs, rng=rng)
        result["heston_calibration_status"] = f"CALIBRATION FAILED: {reason}"
        result["model_actual"] = "Heston (legacy heuristic)"
        result["status"] = f"FALLBACK: legacy heuristic Heston ({reason})"
        result["fallback_reason"] = reason
        return result, regime

    if not DIAGNOSTICS_AVAILABLE:
        return _legacy("diagnostics.py not available")

    calib = calibrate_heston_historical(prices)
    if isinstance(calib, dict):
        return _legacy(calib.get('reason', 'unknown'))

    try:
        result, regime = _run_heston_core(
            prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs,
            kappa=calib.kappa, theta=calib.theta, xi=calib.xi, rho=calib.rho, v0=calib.v0,
            rng=rng, model_actual="Heston",
            status_prefix=f"OK (Historically Estimated Heston; {calib.status})",
        )
    except ValueError as e:
        return _legacy(str(e))
    result["heston_calibration_status"] = f"OK (Historically Estimated Heston; {calib.status})"
    return result, regime

def run_jump_diffusion_calibrated(prices, horizon, n_paths, inflation_daily, user_sentiment,
                                   shock_configs, rng=None, z_threshold=None):
    """Jump-Diffusion using diagnostics.calibrate_jump_diffusion() (robust
    MAD-based jump detection). Calibration FALLBACK status (assumed jump
    parameters) is propagated into status/fallback_reason (Phase A)."""
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma, regime, _ = calibrate_drift(lr, inflation_daily, user_sentiment)
    sigma, sigma_ewma = _blended_sigma(lr, sigma)
    S0 = float(prices.iloc[-1])

    if DIAGNOSTICS_AVAILABLE:
        kwargs = {} if z_threshold is None else {"z_threshold": z_threshold}
        jp = calibrate_jump_diffusion(prices, **kwargs)
        lam_j, mu_j, sig_j = jp.lam, jp.mu_j, jp.sigma_j
        calibration_status = jp.status
    else:
        gm, gstd = float(lr.mean()), float(lr.std())
        jmask = np.abs(lr - gm) > 2.5 * gstd
        jr = lr[jmask]
        if len(jr) > 2:
            lam_j, mu_j, sig_j = len(jr) / len(lr), float(jr.mean()), float(jr.std())
        else:
            lam_j, mu_j, sig_j = 0.02, 0.0, sigma * 0.8
        calibration_status = "FALLBACK: diagnostics.py not available, used legacy 2.5-sigma split"

    sims = _jump_paths(S0, mu, sigma, lam_j, mu_j, sig_j, horizon, n_paths, rng=rng)
    sims = apply_shocks(sims, shock_configs, horizon, S0, rng=rng)
    fallback_reason = calibration_status if calibration_status.startswith("FALLBACK") else None
    result = _summarize(sims, mu, sigma, S0, model_actual="Jump-Diffusion",
                        status=calibration_status, fallback_reason=fallback_reason)
    result["jump_calibration_status"] = calibration_status
    result["sigma_ewma"] = sigma_ewma
    return result, regime

def build_ensemble(results, weights=None, suitability=None, performance=None,
                    alpha=DEFAULT_ALPHA, beta=DEFAULT_BETA, gamma=DEFAULT_GAMMA,
                    rng=None, pool_size=ENSEMBLE_POOL_SIZE):
    """Blends the active models into a single ensemble forecast.

    Weight source priority (highest first):
    1. suitability + performance provided -> data-driven Score_i weighting:
           Score_i = alpha*Performance_i + beta*Suitability_i   (alpha+beta == 1)
           w_data  = Score_i / sum(Score)
           w_final = gamma*w_data + (1-gamma)*(1/N)             (shrinkage toward equal)
       Performance_i MUST be out-of-sample (walk-forward backtest.py output),
       never in-sample fit — see implementation_plan_v5_final.md Locked
       Decision 8. No hard cap is applied to any model's final weight.
    2. weights dict provided (legacy path) -> inverse-RMSE backtest weights,
       as produced by backtest.compute_backtest_weights().
    3. neither provided -> EQUAL weighting across active models. There is no
       hand-picked/hardcoded weight table — an un-backtested, unscored
       ensemble has no principled basis to prefer one model over another.

    Blending (Phase C): POOLED MIXTURE when every active model retains
    paths — ENSEMBLE_POOL_SIZE paths are drawn across models in
    proportion to weights (seeded via rng; deterministic default seed
    when rng omitted) and quantiles/median/prob_loss/ES95/mean are
    computed from the pool. A mixture keeps between-model disagreement
    in the interval width; the previous Vincentization (weighted
    average of quantile curves) systematically narrowed bands when
    models disagreed. Falls back to Vincentization, flagged
    ensemble_method="vincentization_fallback", when paths are missing
    (older/hand-built result dicts).
    """
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1] (got gamma={gamma})")
    active_all = [n for n in results if n != "Ensemble"]
    if not active_all:
        raise ValueError("build_ensemble: no active models in results")

    # Phase A: exclude a fallback duplicate when the real model it
    # duplicates is present (e.g. GARCH fell back to GBM while GBM itself
    # ran — counting both would double-weight GBM). Excluded models get
    # weight 0 and are listed in out["excluded_models"].
    native_actuals = {results[n].get("model_actual", n) for n in active_all
                      if results[n].get("model_actual", n) == n}
    excluded = [n for n in active_all
                if results[n].get("model_actual", n) in native_actuals
                and results[n].get("model_actual", n) != n]
    active = [n for n in active_all if n not in excluded] or active_all
    if active is active_all:
        excluded = []

    if suitability and performance and all(n in suitability and n in performance for n in active):
        if abs((alpha + beta) - 1.0) > 1e-6:
            raise ValueError(f"alpha + beta must equal 1.0 (got alpha={alpha}, beta={beta})")
        # Negative scores clip to 0 — weights can never go negative.
        scores = {n: max(alpha * float(performance[n]) + beta * float(suitability[n]), 0.0)
                  for n in active}
        total_score = sum(scores.values())
        n_models = len(active)
        if total_score > 0:
            w_data = {n: scores[n] / total_score for n in active}
        else:
            w_data = {n: 1.0 / n_models for n in active}
        rw = {n: gamma * w_data[n] + (1 - gamma) * (1.0 / n_models) for n in active}
        weight_source = "suitability_performance"
    elif weights and all(n in weights for n in active) and sum(weights.get(n, 0) for n in active) > 0:
        rw = {n: max(float(weights[n]), 0.0) for n in active}
        weight_source = "backtest"
    else:
        rw = {n: 1.0 for n in active}
        weight_source = "equal"
    rw = {n: max(float(v), 0.0) for n, v in rw.items()}
    tw = sum(rw.values())
    if tw <= 0:
        rw = {n: 1.0 for n in active}
        tw = float(len(active))
    w  = {n: v / tw for n, v in rw.items()}

    L = len(results[active[0]]["mean"])
    S0_vals = [results[n].get("S0") for n in active
               if results[n].get("S0") is not None and np.isfinite(results[n]["S0"])]
    S0 = float(S0_vals[0]) if S0_vals else None

    # ── Phase C pooled mixture ──
    path_arrays = {}
    for n in active:
        p = results[n].get("paths")
        if p is not None and np.ndim(p) == 2 and np.shape(p)[0] == L \
                and np.shape(p)[1] >= 20 and w[n] > 0:
            path_arrays[n] = np.asarray(p, dtype=float)
    out = {}
    if path_arrays and set(path_arrays) == {n for n in active if w[n] > 0}:
        _rng = rng if rng is not None else np.random.default_rng(20261223)
        # Largest-remainder allocation so pool proportions match weights.
        raw_counts = {n: w[n] * pool_size for n in path_arrays}
        counts = {n: int(np.floor(c)) for n, c in raw_counts.items()}
        remainder = pool_size - sum(counts.values())
        for n in sorted(raw_counts, key=lambda m: -(raw_counts[m] - counts[m])):
            if remainder <= 0:
                break
            counts[n] += 1
            remainder -= 1
        chunks = []
        for n, cnt in counts.items():
            if cnt <= 0:
                continue
            idx = _rng.integers(0, path_arrays[n].shape[1], size=cnt)
            chunks.append(path_arrays[n][:, idx])
        pool = np.hstack(chunks)
        out["mean"]   = pool.mean(axis=1)
        out["median"] = np.percentile(pool, 50, axis=1)
        for k, pct in (("p5", 5), ("p10", 10), ("p25", 25),
                       ("p75", 75), ("p90", 90), ("p95", 95)):
            out[k] = np.percentile(pool, pct, axis=1)
        out["paths"] = pool[:, :min(RETAINED_PATHS, pool.shape[1])]
        out["pool_counts"] = counts
        out["ensemble_method"] = "pooled_mixture"
        terminal = pool[-1, :]
        if S0:
            out["prob_loss"] = float((terminal < S0).mean())
            k_es = max(1, int(np.ceil(0.05 * terminal.size)))
            worst = np.partition(terminal, k_es - 1)[:k_es]
            out["terminal_es95_loss_pct"] = max(
                0.0, float(np.mean((S0 - worst) / S0) * 100.0))
            # Realized daily vol of pooled paths (same definition as
            # _summarize), so sigma includes between-model disagreement.
            log_paths = np.log(np.vstack([np.full((1, pool.shape[1]), S0), pool]))
            out["sigma"] = float(np.std(np.diff(log_paths, axis=0)))
        out["mc_se_terminal_mean"] = float(
            np.std(terminal, ddof=1) / np.sqrt(terminal.size))
    else:
        # Vincentization fallback (quantile averaging) — narrower than a
        # mixture when models disagree; flagged, never silent.
        keys = ["mean", "p5", "p25", "p75", "p95"]
        for k in ("median", "p10", "p90"):
            if all(results[n].get(k) is not None for n in active):
                keys.append(k)
        out = {k: np.zeros(L) for k in keys}
        for n in active:
            for k in keys:
                out[k] += w[n] * np.asarray(results[n][k], dtype=float)
        out["ensemble_method"] = "vincentization_fallback"
        out["prob_loss"] = float(sum(w[n] * results[n]["prob_loss"] for n in active))
        out["sigma"] = float(sum(w[n] * results[n]["sigma"] for n in active))
        for k in ("terminal_es95_loss_pct", "mc_se_terminal_mean"):
            if all(results[n].get(k) is not None and np.isfinite(results[n][k])
                   for n in active):
                out[k] = float(sum(w[n] * float(results[n][k]) for n in active))

    # Headline mu uses the SAME weights as the blend (Phase A).
    out["mu"] = float(sum(w[n] * results[n]["mu"] for n in active))
    if "sigma" not in out:
        out["sigma"] = float(sum(w[n] * results[n]["sigma"] for n in active))
    if "prob_loss" not in out:
        out["prob_loss"] = float(sum(w[n] * results[n]["prob_loss"] for n in active))
    if S0 is not None:
        out["S0"] = S0
    out["weights"]       = {n: w.get(n, 0.0) for n in active_all}
    out["weight_source"] = weight_source
    out["excluded_models"] = excluded
    out["model_actual"]  = "Ensemble"
    out["status"]        = ("OK" if not excluded else
                            f"OK; excluded fallback duplicate(s) {excluded} "
                            f"(real model present, weights renormalised)")
    out["fallback_reason"] = None
    return out


# ─────────────────────────────────────────────
# SIGNAL
# ─────────────────────────────────────────────
# signal_label is imported from metrics.py at the top of this file and
# re-exported (Phase E). The old BUY/SELL/HOLD version was removed: the
# label is now descriptive of the forecast distribution only and is not
# investment advice. Signature: signal_label(ret_pct, prob_loss,
# horizon_days=10) -> (label, css_class).

MODEL_COLORS = {
    "GBM":            "#00c8ff",
    "GARCH":          "#00e5a0",
    "Jump-Diffusion": "#ffb830",
    "ARIMA":          "#a855f7",
    "Heston":         "#818cf8",
    "Regime-Switching": "#f472b6",
    "Ensemble":       "#ff6b9d",
}
