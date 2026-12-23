"""
pages/3_🧪_Backtest.py — EGX30 Stochastic Forecaster: Walk-Forward Backtest page.
Out-of-sample validation of the 6 model engines: expanding-window, no
look-ahead, distributional scoring (Phase B: log-RMSE, interval coverage,
pinball loss, CRPS, Diebold-Mariano vs the Naive baseline) alongside the
legacy RMSE/MAE/MAPE/directional-accuracy. Naive (persistence) and Drift RW
(random walk with drift) baselines are always scored as references.
Produces data-driven ensemble weights (inverse-MSE, shrunk toward equal,
capped, worse-than-naive zeroed) that the Forecast page picks up
automatically for the same ticker, and evaluates the ensemble itself
out-of-sample (weights for each outer fold come from past folds only).
Phase C: also evaluates conformal calibration out-of-sample (coverage
before vs after, calibration from past folds only) and saves the fold
records with the weights so the Forecast page can calibrate its intervals
for the same ticker at the same horizon.
"""

import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date

from common import (
    inject_css, EGX30, get_working_tickers_status, load_data_with_metadata,
    render_data_banner, validate_price_data, MODEL_COLORS,
)
from metrics import cairo_now
from backtest import walk_forward_backtest, compute_backtest_weights, MODEL_FUNCS

try:
    # Phase B: ensemble out-of-sample evaluation. Guarded so the page still
    # loads (without that section) if backtest.py predates it.
    from backtest import ensemble_oos_evaluation
except ImportError:  # pragma: no cover - integration fallback
    ensemble_oos_evaluation = None

try:
    # Phase C: conformal calibration (core in conformal.py). Guarded the
    # same way so the page still loads without that section if the module
    # is absent; when present it is used exactly via its frozen API.
    import conformal
except ImportError:  # pragma: no cover - integration fallback
    conformal = None

BASELINE_MODELS = ("Naive", "Drift RW")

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



st.set_page_config(
    page_title="EGX30 Forecaster · Backtest",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)
inject_css()


def _finite(v):
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _fmt(v, spec=".2f", suffix=""):
    """Format a metric, 'n/a' for missing/NaN instead of crashing or
    printing 'nan' (Phase B metrics may be absent for failed models)."""
    return f"{float(v):{spec}}{suffix}" if _finite(v) else "n/a"


def _fmt_pct_frac(v, spec=".0f"):
    """Format a 0-1 fraction (coverage, directional accuracy) as a %."""
    return f"{float(v) * 100:{spec}}%" if _finite(v) else "n/a"


def _fmt_p(v):
    if not _finite(v):
        return "n/a"
    return "<0.001" if float(v) < 0.001 else f"{float(v):.3f}"


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">🧪 WALK-FORWARD BACKTEST</div>', unsafe_allow_html=True)

    ticker = _pick_ticker()

    start_date = date(2018, 1, 1)
    end_date   = date.today()

    st.markdown("---")

    candidate_models = [m for m in MODEL_FUNCS if m not in BASELINE_MODELS]
    selected_models = st.multiselect(
        "Models to backtest",
        candidate_models,
        default=candidate_models,
        help="Naive (persistence) and Drift RW baselines are always scored alongside "
             "as references — they are never ensemble members.",
    )

    n_folds = st.slider("Number of folds", min_value=3, max_value=40, value=25,
                         help="Each fold is a separate out-of-sample test window. More folds = "
                              "more robust metrics, but needs more history and more runtime.")
    test_horizon = st.slider("Test horizon per fold (trading days)", min_value=5, max_value=30, value=10,
                              help="How many days ahead each fold forecasts, then checks against what actually happened.")
    min_train = st.slider("Minimum training window (trading days)", min_value=100, max_value=500, value=250, step=10,
                           help="Minimum history required before the first fold. 250 ≈ 1 trading year.")
    bt_seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1,
                              help="Same seed + same inputs = identical backtest.")
    n_paths_bt = st.select_slider("Monte Carlo paths per fold", options=[500, 1000, 2000, 5000], value=1000,
                                   help="Paths per model per fold. More paths = less Monte Carlo noise in "
                                        "coverage/CRPS, but proportionally slower.")

    _n_runs = n_folds * (len(selected_models) + len(BASELINE_MODELS))
    st.caption(
        f"⏱ Runtime honesty: this is {n_folds} folds × "
        f"{len(selected_models) + len(BASELINE_MODELS)} models (incl. 2 baselines) × "
        f"{n_paths_bt:,} paths = {_n_runs} model fits/simulations. At the defaults "
        f"(25 × 8 × 1,000) expect about a minute (ARIMA order selection + "
        f"regime-switching fits are the slow part) — reduce folds or paths for a "
        f"quick look, and treat a quick look as indicative only."
    )

    st.markdown("---")
    run = st.button("▶  RUN BACKTEST", use_container_width=True)
    if run:
        st.session_state["bt_has_run"] = True
        for k in ["bt_metrics", "bt_folds", "bt_warns", "bt_ticker_used",
                  "bt_params_used", "bt_ensemble_oos"]:
            st.session_state.pop(k, None)

# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hero-wrap">
  <div class="hero-badge">⬡ EGX30 STOCHASTIC FORECASTER · BACKTEST</div>
  <div class="hero-title">Walk-Forward Validation</div>
  <div class="hero-sub">
    Expanding-window, out-of-sample, no look-ahead. Each fold trains only on data
    up to its cutoff and is scored — point <i>and</i> distribution (coverage, CRPS,
    pinball) — against what actually happened next, vs Naive and Drift RW baselines.<br>
    Produces data-driven ensemble weights and an out-of-sample check of the ensemble itself.<br>
    Statistical / stochastic models — not financial advice
  </div>
  <div class="hero-ticker">◉ {EGX30.get(ticker, ticker)}  ({ticker})</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# IDLE STATE
# ─────────────────────────────────────────────
if not st.session_state.get("bt_has_run", False):
    st.markdown("""
    <div class="info-banner">
      ◆ Pick a stock and which models to test, then press <b>RUN BACKTEST</b>
      (defaults: 25 folds × 10-day horizon × 1,000 paths — about a minute)<br>
      ◆ Each fold is a separate, non-overlapping out-of-sample test window at the end of history<br>
      ◆ Training data for each fold NEVER includes any date inside or after that fold's test window<br>
      ◆ Naive and Drift RW baselines are always scored too — a model that can't beat them
      has no demonstrated skill<br>
      ◆ Once run, this page's ensemble weights are used automatically on the Forecast page for the same ticker<br>
      ◆ Phase C: conformal calibration is checked out-of-sample (coverage before vs after) and the
      fold records are saved with the weights so Forecast intervals can be corrected at the same horizon
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if not selected_models:
    st.error("Select at least one model.")
    st.stop()

# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
params_key = (str(start_date), str(end_date), tuple(selected_models), n_folds,
              test_horizon, min_train, n_paths_bt, int(bt_seed))

needs = (run
         or "bt_metrics" not in st.session_state
         or st.session_state.get("bt_ticker_used") != ticker
         or st.session_state.get("bt_params_used") != params_key)

if needs:
    with st.spinner("Fetching price data…"):
        prices, data_metadata = load_data_with_metadata(
            ticker, start_date, end_date, live=False)
    data_volume = _metadata_volume(data_metadata)

    data_ok, data_errors, data_warnings = validate_price_data(
        prices, requested_models=selected_models, min_length=min_train + test_horizon
    )
    if not data_ok:
        for e in data_errors:
            st.error(e)
        st.stop()
    for w in data_warnings:
        st.warning(w)

    prog = st.progress(0, text="Starting backtest…")
    def _cb(frac, msg):
        prog.progress(min(frac, 1.0), text=msg)

    metrics, folds, warns = walk_forward_backtest(
        prices, selected_models, n_folds=n_folds, test_horizon=test_horizon,
        min_train=min_train, n_paths_bt=n_paths_bt, progress_cb=_cb,
        seed=int(bt_seed), include_drift=True,
    )
    prog.empty()

    ensemble_oos = None
    if ensemble_oos_evaluation is not None and folds:
        try:
            ensemble_oos = ensemble_oos_evaluation(folds, burn_in=8)
        except Exception as e:  # never lose the whole backtest over this section
            warns = list(warns) + [f"Ensemble out-of-sample evaluation failed: {e}"]

    st.session_state.update(dict(
        bt_metrics=metrics, bt_folds=folds, bt_warns=warns,
        bt_ticker_used=ticker, bt_params_used=params_key,
        bt_prices=prices, bt_ran_at=cairo_now(),
        bt_data_metadata=data_metadata, bt_data_volume=data_volume,
        bt_ensemble_oos=ensemble_oos,
    ))
else:
    prices = st.session_state.get("bt_prices")
    data_metadata = st.session_state.get("bt_data_metadata")
    data_volume = st.session_state.get("bt_data_volume")
    metrics = st.session_state["bt_metrics"]
    folds   = st.session_state["bt_folds"]
    warns   = st.session_state["bt_warns"]
    ensemble_oos = st.session_state.get("bt_ensemble_oos")

for w in warns:
    st.warning(w)

if not metrics:
    st.error("Backtest produced no usable results — see warnings above.")
    st.stop()

if prices is not None and len(prices):
    render_data_banner(prices, ticker, volume=data_volume, metadata=data_metadata)

# Display order: selected candidates first, then baselines, then anything else.
_order = list(selected_models) + [m for m in BASELINE_MODELS if m in metrics] \
    + [m for m in metrics if m not in selected_models and m not in BASELINE_MODELS]
valid_models = [m for m in _order
                if m in metrics and metrics[m].get("n_folds_used", 0) > 0]
if not valid_models:
    st.error("Every model failed on every fold — no usable backtest results. See warnings above.")
    st.stop()

# Actual fold count + test-window date range (requested ≠ actual when
# history is short — say so instead of implying 25 folds happened).
_fold_ids = {f.get("fold") for f in folds if isinstance(f, dict) and f.get("fold") is not None}
actual_folds = len(_fold_ids) if _fold_ids else max(
    (metrics[m].get("n_folds_used", 0) + metrics[m].get("n_folds_failed", 0)
     for m in metrics), default=0)
_cutoffs = sorted(str(f["cutoff_date"]) for f in folds
                  if isinstance(f, dict) and f.get("cutoff_date"))
_test_ends = sorted(str(f["test_end_date"]) for f in folds
                    if isinstance(f, dict) and f.get("test_end_date"))
_date_range = (f" · test windows {_cutoffs[0]} → {_test_ends[-1]}"
               if _cutoffs and _test_ends else "")

# ─────────────────────────────────────────────
# METRICS TABLE
# ─────────────────────────────────────────────
st.markdown(f"""
<div style="font-size:11px;color:#5a7a99;margin-bottom:14px;">
🕒 Backtest run on <b style="color:#e8f4ff;">{st.session_state.get("bt_ran_at", cairo_now()).strftime("%d %b %Y, %H:%M:%S")} Cairo</b>
&nbsp;·&nbsp; {actual_folds} of {n_folds} folds actually run · {test_horizon}-day horizon per fold
· expanding training window (min {min_train} days) · {n_paths_bt:,} paths/fold · seed {int(bt_seed)}{_date_range}
</div>
""", unsafe_allow_html=True)

if actual_folds < 10:
    st.warning(
        f"⚠️ Only {actual_folds} fold(s) actually ran (< 10): every metric below has wide "
        f"sampling uncertainty, coverage percentages move in coarse steps, and the "
        f"Diebold–Mariano p-values are indicative at best. Do not rank models on this alone."
    )

tbl = "<table class='model-table'><thead><tr>"
tbl += ("<th>Model</th><th>log-RMSE</th><th>RMSE %</th><th>Directional</th>"
        "<th>Coverage90 (nom. 90%)</th><th>Coverage50</th><th>CRPS</th>"
        "<th>Pinball50</th><th>MC SE %</th><th>Folds used/failed</th>"
        "<th>DM p vs Naive</th>")
tbl += "</tr></thead><tbody>"
_far_coverage = []
for m in valid_models:
    v = metrics[m]
    mc = MODEL_COLORS.get(m, "#94a3b8")
    da_str = "n/a" if m == "Naive" else _fmt_pct_frac(v.get("directional_accuracy"))
    cov90 = v.get("coverage90")
    cov90_str = _fmt_pct_frac(cov90)
    if _finite(cov90) and abs(float(cov90) - 0.90) > 0.10:
        cov90_str += " ⚠"
        _far_coverage.append((m, float(cov90)))
    dm_str = "n/a (reference)" if m == "Naive" else _fmt_p(v.get("dm_p_vs_naive"))
    tbl += (
        f"<tr>"
        f"<td style='color:{mc};font-weight:700'>{m}</td>"
        f"<td>{_fmt(v.get('log_rmse'), '.4f')}</td>"
        f"<td>{_fmt(v.get('rmse_pct'), '.2f', '%')}</td>"
        f"<td>{da_str}</td>"
        f"<td>{cov90_str}</td>"
        f"<td>{_fmt_pct_frac(v.get('coverage50'))}</td>"
        f"<td>{_fmt(v.get('crps'), '.4f')}</td>"
        f"<td>{_fmt(v.get('pinball50'), '.4f')}</td>"
        f"<td>{_fmt(v.get('mc_se_pct'), '.2f', '%')}</td>"
        f"<td>{v.get('n_folds_used', 0)}/{v.get('n_folds_failed', 0)}</td>"
        f"<td>{dm_str}</td>"
        f"</tr>"
    )
tbl += "</tbody></table>"
st.markdown(tbl, unsafe_allow_html=True)

_metrics_df = pd.DataFrame([
    dict(Model=m, **{k: v for k, v in metrics[m].items()}) for m in valid_models
])
st.download_button(
    "⬇ Download Metrics Summary CSV",
    _metrics_df.to_csv(index=False).encode("utf-8-sig"),
    f"{ticker}_backtest_summary.csv", "text/csv",
)

_cov_note = ""
if _far_coverage:
    _cov_note = ("<br>◆ ⚠ <b>Coverage far from nominal:</b> " + "; ".join(
        f"{m} covered {c*100:.0f}% of outcomes with its nominal 90% interval "
        f"({'too narrow / overconfident' if c < 0.90 else 'too wide / underconfident'})"
        for m, c in _far_coverage)
        + ". These are the RAW (uncalibrated) intervals, so miscoverage is expected "
          "to show up here rather than be hidden — the Conformal Calibration section "
          "below tests whether correcting for exactly this gap helps out-of-sample.")

st.markdown(f"""
<div class="info-banner" style="margin-top:14px;">
◆ <b>log-RMSE</b> (terminal log-price error) is the headline point score — scale-free and
symmetric for up/down moves. <b>RMSE %</b> is the legacy price-level version, kept for continuity.<br>
◆ <b>Coverage90 / Coverage50</b>: fraction of folds where the actual terminal price landed inside
the model's P5–P95 (nominal 90%) / P25–P75 (nominal 50%) interval. Well-calibrated ≈ nominal;
far below = overconfident, far above = uselessly wide.{_cov_note}<br>
◆ <b>CRPS</b> and <b>Pinball50</b> score the whole predictive distribution / median — lower is
better, and they punish both wrong location <i>and</i> wrong width. <b>MC SE %</b> is the Monte
Carlo standard error: metric differences smaller than ~2× MC SE may be simulation noise.<br>
◆ <b>Directional</b> is the fraction of folds calling up-vs-down correctly (n/a for Naive — it
predicts no move). <b>DM p vs Naive</b> is a Diebold–Mariano test of equal predictive accuracy
against persistence: p &lt; 0.05 is evidence the model actually beats doing nothing; p ≥ 0.05
means "not distinguishable from Naive on these folds", however good the RMSE looks.
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CHART: log-RMSE + Coverage90
# ─────────────────────────────────────────────
bfig = make_subplots(rows=1, cols=2,
                     subplot_titles=["log-RMSE (lower = better)",
                                     "Coverage90 vs 90% nominal"])
mnames  = valid_models
mcolors = [MODEL_COLORS.get(m, "#94a3b8") for m in mnames]
log_rmses = [float(metrics[m]["log_rmse"]) if _finite(metrics[m].get("log_rmse")) else None
             for m in mnames]
cov90s = [float(metrics[m]["coverage90"]) * 100 if _finite(metrics[m].get("coverage90")) else None
          for m in mnames]

bfig.add_trace(go.Bar(x=mnames, y=log_rmses, marker_color=mcolors, marker_line_width=0,
                       text=[f"{v:.4f}" if v is not None else "n/a" for v in log_rmses],
                       textposition="outside",
                       textfont=dict(size=11, color="#e8f4ff"), showlegend=False), row=1, col=1)
bfig.add_trace(go.Bar(x=mnames, y=cov90s, marker_color=mcolors, marker_line_width=0,
                       text=[f"{v:.0f}%" if v is not None else "n/a" for v in cov90s],
                       textposition="outside",
                       textfont=dict(size=11, color="#e8f4ff"), showlegend=False), row=1, col=2)
bfig.add_hline(y=90, line_dash="dot", line_color="rgba(255,255,255,0.35)", row=1, col=2,
               annotation_text="90% nominal", annotation_font_size=9,
               annotation_font_color="rgba(255,255,255,0.5)")
bfig.update_layout(
    template="plotly_dark", paper_bgcolor="#020408", plot_bgcolor="#070d16",
    height=380, margin=dict(l=16, r=16, t=48, b=16), font=dict(color="#94a3b8"),
)
bfig.update_xaxes(tickfont=dict(size=10), gridcolor="rgba(255,255,255,0.03)")
bfig.update_yaxes(gridcolor="rgba(255,255,255,0.04)", tickfont=dict(size=10))
bfig.update_yaxes(range=[0, 105], row=1, col=2)
st.plotly_chart(bfig, use_container_width=True)

# ─────────────────────────────────────────────
# ENSEMBLE OUT-OF-SAMPLE EVALUATION
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="sidebar-title" style="border:none;padding:0;">🧮 Ensemble Out-of-Sample Check</div>',
            unsafe_allow_html=True)

if not ensemble_oos or not ensemble_oos.get("strategies"):
    st.info(
        "Ensemble out-of-sample evaluation is unavailable for this run "
        "(needs the Phase B backtest engine and enough folds past the burn-in). "
        "Per-model metrics above still stand; do not assume the weighted ensemble "
        "beats equal weighting or the baselines until this check runs."
    )
else:
    strategies = ensemble_oos["strategies"]
    burn_in = ensemble_oos.get("burn_in", 8)
    n_outer = ensemble_oos.get("n_outer_folds")
    st.markdown(
        f"<div style='font-size:11px;color:#5a7a99;margin-bottom:10px;'>"
        f"First {burn_in} folds are burn-in (used only to learn weights); the "
        f"{n_outer if n_outer is not None else '?'} outer fold(s) after that are scored. "
        f"For every outer fold, weights come from <b>past folds only</b> — no look-ahead.</div>",
        unsafe_allow_html=True,
    )
    etbl = "<table class='model-table'><thead><tr>"
    etbl += ("<th>Strategy</th><th>log-RMSE</th><th>RMSE %</th><th>Coverage90</th>"
             "<th>CRPS</th><th>Directional</th><th>Outer folds</th>")
    etbl += "</tr></thead><tbody>"
    for name in ["Weighted Ensemble", "Equal Ensemble", "Naive", "Drift RW"]:
        s = strategies.get(name)
        if not isinstance(s, dict):
            continue
        etbl += (
            f"<tr><td style='font-weight:700'>{name}</td>"
            f"<td>{_fmt(s.get('log_rmse'), '.4f')}</td>"
            f"<td>{_fmt(s.get('rmse_pct'), '.2f', '%')}</td>"
            f"<td>{_fmt_pct_frac(s.get('coverage90'))}</td>"
            f"<td>{_fmt(s.get('crps'), '.4f')}</td>"
            f"<td>{'n/a' if name == 'Naive' else _fmt_pct_frac(s.get('directional_accuracy'))}</td>"
            f"<td>{s.get('n_folds_used', n_outer if n_outer is not None else 'n/a')}</td></tr>"
        )
    etbl += "</tbody></table>"
    st.markdown(etbl, unsafe_allow_html=True)

    # Honest dynamic verdict on log-RMSE — say it plainly either way.
    def _lr(name):
        s = strategies.get(name) or {}
        return float(s["log_rmse"]) if _finite(s.get("log_rmse")) else None

    w_lr, e_lr, n_lr = _lr("Weighted Ensemble"), _lr("Equal Ensemble"), _lr("Naive")
    verdicts = []
    if w_lr is not None and e_lr is not None:
        verdicts.append(
            "the weighted ensemble beat equal weighting out-of-sample on log-RMSE"
            if w_lr < e_lr else
            "the weighted ensemble did NOT beat equal weighting out-of-sample on "
            "log-RMSE — the backtest-derived weights added no demonstrated value here")
    if w_lr is not None and n_lr is not None:
        verdicts.append(
            "and beat Naive persistence" if (w_lr < n_lr and verdicts) else
            "the weighted ensemble beat Naive persistence" if w_lr < n_lr else
            "and did NOT beat Naive persistence — no demonstrated skill over doing nothing"
            if verdicts else
            "the weighted ensemble did NOT beat Naive persistence")
    caption = ("On these outer folds, " + " ".join(verdicts) + ".") if verdicts else \
        "Not enough finite outer-fold scores to judge the ensemble against the baselines."
    if ensemble_oos.get("note"):
        caption += f" {ensemble_oos['note']}"
    caption += (" Outer-fold counts are small, so treat this as evidence, not proof — "
                "and weights learned at this horizon may not transfer to a different one.")
    st.caption(caption)

# ─────────────────────────────────────────────
# CONFORMAL CALIBRATION (Phase C) — honest out-of-sample check
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="sidebar-title" style="border:none;padding:0;">🎯 Conformal Calibration (Phase C)</div>',
            unsafe_allow_html=True)
st.caption(
    "Raw model intervals often miss more (or less) often than their nominal level — "
    "e.g. a \"90%\" P5–P95 band that only contained the outcome in 70% of folds. "
    "Conformal calibration measures those past misses in this backtest and widens or "
    "shrinks future bands by that amount (recency-weighted, so recent folds count more). "
    "Below, that correction is itself tested out-of-sample: for each outer fold, "
    "calibration uses past folds only, then raw vs calibrated coverage is scored on "
    "the same outer folds."
)

if conformal is None:
    st.info(
        "Conformal calibration is unavailable (conformal.py not found). Per-model and "
        "ensemble metrics above still stand, but intervals remain uncalibrated — "
        "nominal 90% need not cover 90% of outcomes."
    )
elif not folds:
    st.info("No fold records from this run, so there is nothing to calibrate from.")
else:
    _conf_eval = None
    try:
        _conf_eval = conformal.conformal_oos_evaluation(folds)
    except Exception as e:  # never lose the whole backtest over this section
        st.warning(f"Conformal out-of-sample evaluation failed: {e}")

    _conf_models = (_conf_eval or {}).get("models") or {}
    if _conf_eval is not None and not _conf_models:
        _burn = _conf_eval.get("burn_in", 8)
        st.info(
            f"Not enough folds to evaluate conformal calibration out-of-sample: the first "
            f"{_burn} folds are burn-in (calibration needs at least "
            f"{getattr(conformal, 'MIN_CALIBRATION_FOLDS', 8)} past folds before any outer "
            f"fold can be scored), and this run produced {actual_folds} fold(s). "
            f"Run more folds (25 by default, if history allows) to see coverage before vs after."
        )
    elif _conf_models:
        _burn = _conf_eval.get("burn_in", 8)
        _n_outer = _conf_eval.get("n_outer_folds")
        st.markdown(
            f"<div style='font-size:11px;color:#5a7a99;margin-bottom:10px;'>"
            f"Burn-in {_burn} folds · {_n_outer if _n_outer is not None else '?'} outer fold(s) "
            f"scored · method {_conf_eval.get('method', 'interval')} "
            f"(interval-delta conformal; per-quantile shifts are an option in code, "
            f"not the default) · recency half-life "
            f"{_conf_eval.get('half_life_folds', 12)} folds. Coverage is shown "
            f"<b>before → after</b> calibration; nominal levels are 50% / 80% / 90%.</div>",
            unsafe_allow_html=True,
        )

        def _cov_pair(before, after, key):
            return (f"{_fmt_pct_frac((before or {}).get(key))} → "
                    f"{_fmt_pct_frac((after or {}).get(key))}")

        def _width_pair(before, after):
            wb = (before or {}).get("width90_pct")
            wa = (after or {}).get("width90_pct")
            if _finite(wb) and _finite(wa):
                return f"{float(wb):.1f}% → {float(wa):.1f}% ({float(wa) - float(wb):+.1f}pp)"
            return f"{_fmt(wb, '.1f', '%')} → {_fmt(wa, '.1f', '%')}"

        # Candidate models first, then ensemble strategies, then baselines.
        _conf_order = (
            [m for m in selected_models if m in _conf_models]
            + [m for m in ("Weighted Ensemble", "Equal Ensemble") if m in _conf_models]
            + [m for m in BASELINE_MODELS if m in _conf_models]
            + [m for m in _conf_models
               if m not in selected_models
               and m not in ("Weighted Ensemble", "Equal Ensemble") + BASELINE_MODELS]
        )
        ctbl = "<table class='model-table'><thead><tr>"
        ctbl += ("<th>Model / Strategy</th><th>Coverage50<br>before → after</th>"
                 "<th>Coverage80<br>before → after</th>"
                 "<th>Coverage90<br>before → after</th>"
                 "<th>Width90 (% of price)<br>before → after</th>"
                 "<th>Pinball95<br>before → after</th>"
                 "<th>Mean Δ90 (log)</th><th>Outer folds</th>")
        ctbl += "</tr></thead><tbody>"
        _conf_verdicts = []
        for m in _conf_order:
            entry = _conf_models[m] or {}
            before, after = entry.get("before") or {}, entry.get("after") or {}
            mc = MODEL_COLORS.get(m, "#e8f4ff")
            ctbl += (
                f"<tr><td style='color:{mc};font-weight:700'>{m}</td>"
                f"<td>{_cov_pair(before, after, 'coverage50')}</td>"
                f"<td>{_cov_pair(before, after, 'coverage80')}</td>"
                f"<td>{_cov_pair(before, after, 'coverage90')}</td>"
                f"<td>{_width_pair(before, after)}</td>"
                f"<td>{_fmt(before.get('pinball95'), '.4f')} → "
                f"{_fmt(after.get('pinball95'), '.4f')}</td>"
                f"<td>{_fmt(entry.get('mean_delta90'), '+.3f')}</td>"
                f"<td>{entry.get('n_outer', 'n/a')}</td></tr>"
            )
            cb, ca = before.get("coverage90"), after.get("coverage90")
            if _finite(cb) and _finite(ca):
                d_before, d_after = abs(float(cb) - 0.90), abs(float(ca) - 0.90)
                if d_after < d_before - 1e-9:
                    _conf_verdicts.append(
                        f"{m} coverage90 moved closer to 90% "
                        f"({float(cb)*100:.0f}% → {float(ca)*100:.0f}%)")
                elif d_after > d_before + 1e-9:
                    _conf_verdicts.append(
                        f"{m} coverage90 moved FARTHER from 90% "
                        f"({float(cb)*100:.0f}% → {float(ca)*100:.0f}%)")
                else:
                    _conf_verdicts.append(
                        f"{m} coverage90 was unchanged at {float(ca)*100:.0f}%")
        ctbl += "</tbody></table>"
        st.markdown(ctbl, unsafe_allow_html=True)

        if _conf_verdicts:
            st.caption("Verdict on these outer folds: " + "; ".join(_conf_verdicts) + ".")
        st.caption(
            "How to read this honestly: calibration uses past folds only (no look-ahead), "
            "but the textbook conformal coverage guarantee needs exchangeability — future "
            "folds statistically interchangeable with past ones — which markets violate "
            "under regime change. So this is an empirical correction measured on recent "
            "history, not a guarantee that the next 90% band covers with 90% probability. "
            f"With only {_n_outer if _n_outer is not None else 'few'} outer fold(s), each "
            "coverage percentage has wide binomial uncertainty (one fold more or less "
            "inside the band moves it in coarse steps), and a wider band trivially covers "
            "more — check Width90 and Pinball95 alongside coverage so 'better coverage' "
            "is not just 'wider interval'. Ensemble fold records here are Vincentized "
            "(weighted quantile averages) while the live Forecast ensemble pools paths, "
            "so the ensemble deltas transfer only approximately. "
            "To use calibration on the Forecast page, click 'Use these weights in "
            "Forecast' below — the fold records are saved with the weights — then forecast "
            f"the same ticker at the same {test_horizon}-day horizon with the conformal "
            "toggle on (Advanced Settings, on by default)."
        )
        if _conf_eval.get("note"):
            st.caption(_conf_eval["note"])

# ─────────────────────────────────────────────
# FOLD-BY-FOLD DETAIL
# ─────────────────────────────────────────────
with st.expander("Fold-by-fold detail"):
    fdf = pd.DataFrame(folds)
    if len(fdf):
        show_cols = ["model", "fold", "cutoff_date", "test_end_date",
                     "actual_terminal", "median_terminal", "p5", "p95",
                     "coverage90", "crps", "log_residual",
                     "rmse_pct", "mae_pct", "directional_hit", "failed"]
        show_cols = [c for c in show_cols if c in fdf.columns]
        st.dataframe(fdf[show_cols], use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download Fold-by-Fold CSV",
            fdf.to_csv(index=False).encode("utf-8-sig"),
            f"{ticker}_backtest_folds.csv", "text/csv",
        )

# ─────────────────────────────────────────────
# DATA-DRIVEN ENSEMBLE WEIGHTS
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="sidebar-title" style="border:none;padding:0;">📐 Data-Driven Ensemble Weights</div>', unsafe_allow_html=True)

weights = compute_backtest_weights(metrics)

if not weights:
    st.warning(
        "No model produced valid out-of-sample folds (or every model was worse than "
        "Naive) — cannot compute data-driven weights. The Forecast page will keep "
        "using equal weighting for this ticker until a backtest succeeds."
    )
else:
    zeroed = [m for m in selected_models if not weights.get(m)]
    if zeroed:
        st.info(
            f"Zero weight (no valid folds, or worse than Naive out-of-sample): {zeroed}. "
            f"Their share is redistributed among the rest. Naive/Drift RW are references "
            f"and never receive ensemble weight."
        )

    wtbl = "<table class='model-table'><thead><tr><th>Model</th><th>Weight</th><th>Basis (log-RMSE)</th></tr></thead><tbody>"
    for m in sorted(selected_models, key=lambda m: -weights.get(m, 0.0)):
        mc = MODEL_COLORS.get(m, "#94a3b8")
        basis = _fmt((metrics.get(m) or {}).get("log_rmse"), ".4f")
        wtbl += (f"<tr><td style='color:{mc};font-weight:700'>{m}</td>"
                  f"<td>{weights.get(m, 0.0)*100:.1f}%</td><td>{basis}</td></tr>")
    wtbl += "</tbody></table>"
    st.markdown(wtbl, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-banner" style="margin-top:12px;">
    ◆ Weights are <b>inverse-MSE</b> on out-of-sample log error, <b>shrunk toward equal
    weighting</b> (fold counts are small, so raw inverse-MSE over-trusts noise), <b>capped at
    40%</b> per model, and any model <b>worse than Naive is zeroed</b> rather than rewarded
    for showing up. Nothing here is hand-picked.<br>
    ◆ These weights apply to <b>this ticker only</b>, at roughly this horizon. Re-run the
    backtest for other tickers (or a very different horizon) before trusting their weighting.
    </div>
    """, unsafe_allow_html=True)

    if st.button("✅  Use these weights in Forecast", use_container_width=True):
        # Provenance travels with the weights so the Forecast page and the
        # PDF report can state exactly what evidence they rest on.
        ensemble_oos_summary = None
        if ensemble_oos:
            ensemble_oos_summary = {
                k: ensemble_oos.get(k)
                for k in ("burn_in", "n_outer_folds", "strategies", "note")
            }
        st.session_state["backtest_weights"] = dict(
            ticker=ticker, weights=weights, computed_at=cairo_now(),
            n_folds=actual_folds, n_folds_requested=n_folds,
            test_horizon=test_horizon, min_train=min_train,
            seed=int(bt_seed), n_paths_bt=n_paths_bt,
            test_window_range=(_cutoffs[0], _test_ends[-1])
                if _cutoffs and _test_ends else None,
            metrics=metrics,  # raw walk-forward metrics, incl. Naive/Drift RW —
                               # lets the Forecast page compute out-of-sample
                               # Performance_i (compute_performance_scores) for
                               # Score_i = alpha*Performance_i + beta*Suitability_i.
            ensemble_oos=ensemble_oos_summary,
            # Phase C: full fold records travel with the weights so the
            # Forecast page can conformal-calibrate per-model intervals
            # (records where model == name), and the ensemble outer-fold
            # records so it can calibrate the Weighted Ensemble itself.
            # Calibration is only applied there when ticker AND horizon
            # match this backtest (test_horizon above).
            calibration_records=folds,
            ensemble_outer_records=(ensemble_oos.get("outer_fold_records")
                                    if ensemble_oos else []) or [],
        )
        st.success(
            f"Saved. The Forecast page will now use these backtest-derived weights for "
            f"{ticker} until you re-run this backtest or pick a different ticker there. "
            f"The fold records were saved too, so conformal calibration (Phase C) can "
            f"correct its intervals when the forecast horizon matches this backtest's "
            f"{test_horizon}-day horizon."
        )

active_bt = st.session_state.get("backtest_weights")
if active_bt:
    _computed = active_bt.get("computed_at")
    _computed_str = (_computed.strftime('%d %b %Y, %H:%M Cairo')
                     if hasattr(_computed, "strftime") else str(_computed))
    st.markdown(f"""
    <div class="banner-success">
    🧪 Currently active on the Forecast page: backtest weights for <b>{active_bt.get('ticker')}</b>,
    computed {_computed_str}
    ({active_bt.get('n_folds')} folds × {active_bt.get('test_horizon')}d horizon).
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
⚠ <b>What this validates, and what it doesn't.</b> This backtest now scores each model's
full predictive distribution (coverage, pinball, CRPS) and the ensemble itself out-of-sample,
against Naive and Drift RW baselines — and conformal calibration (Phase C) is itself
checked out-of-sample above, but it is an empirical correction from past folds, not a
coverage guarantee: under regime change, nominal 90% intervals still need not cover 90%
of future outcomes (the Coverage90 column and the before/after table show the gap
instead of hiding it). It still does NOT backtest the shock-scenario engine (shocks are
hypothetical "what if" events with nothing historical to check them against), DM tests on
few folds are indicative only, and a short EGX listing history may not support enough folds
for a robust read. Past out-of-sample accuracy is not a guarantee of future accuracy.
</div>
""", unsafe_allow_html=True)
