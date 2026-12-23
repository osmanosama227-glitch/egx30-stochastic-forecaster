"""
pages/1_📈_Forecast.py — EGX30 Stochastic Forecaster: Forecast page.
Monte Carlo price projection (6 models: GBM / GJR-GARCH skew-t / Jump-Diffusion /
ARIMA / Heston / Regime-Switching / Ensemble),
model comparison, risk metrics, and the raw forecast data table.
Phase C: optional conformal calibration (Advanced Settings, on by default)
corrects the interval bands using fold records saved from a Backtest run for
the same ticker at the same horizon — an empirical correction measured on
past folds, not a coverage guarantee.
For pure historical price analysis, see the "Analysis" page in the sidebar.
"""

import re

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date
from scipy import stats

from common import (
    inject_css, EGX30, get_working_tickers_status, load_data_with_metadata,
    render_data_banner, validate_price_data,
    run_gbm, run_garch, run_jump_diffusion, run_arima, run_heston,
    run_regime_switching, build_ensemble,
    egx_bdate_range, _hex_to_rgb, signal_label, MODEL_COLORS,
    DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, TRADING_DAYS_YEAR,
)
from metrics import cairo_now, historical_var_cvar, signal_thresholds_text
from diagnostics import (
    HistoricalDiagnostics, ModelSuitabilityEngine, ModelRoleClassifier,
    DEFAULT_JUMP_Z_THRESHOLD,
)
from caching import (
    diagnostics_cached, suitability_cached, stress_episodes_cached,
    SIMULATION_PRESETS, DEFAULT_SIMULATION_PRESET,
)
from backtest import compute_performance_scores, compute_performance_scores_detailed
from report import build_forecast_pdf

try:
    # Phase C: conformal calibration (core in conformal.py, frozen API:
    # calibrate_conformal / apply_conformal_result / calibration_version /
    # MIN_CALIBRATION_FOLDS). Guarded so the page still loads — with
    # calibration reported unavailable — if the module is absent.
    import conformal
except ImportError:  # pragma: no cover - integration fallback
    conformal = None


def _conf_finite(v):
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _conf_delta_str(calibration, level="0.90"):
    """Human-readable interval delta (log-space) from a calibration dict."""
    delta = ((calibration or {}).get("interval_deltas") or {}).get(level)
    if not _conf_finite(delta):
        return "n/a"
    delta = float(delta)
    # Each bound shifts by roughly exp(delta)-1 in price terms.
    return f"{delta:+.3f} log (≈{(np.exp(delta) - 1) * 100:+.1f}% per bound)"


def _conformal_context(ticker, forecast_days, selected_models):
    """Work out what conformal calibration is available for this forecast.

    Source: st.session_state["backtest_weights"] saved by the Backtest page,
    used ONLY when the ticker matches AND the backtest test_horizon equals
    the forecast horizon AND calibration_records were saved. Per-model
    calibration comes from fold records where model == name. The ensemble
    is calibrated from the saved Weighted Ensemble outer-fold records when
    there are at least MIN_CALIBRATION_FOLDS of them; otherwise the
    ensemble band stays raw and only per-model bands are calibrated
    (stated in the caption — no pooled substitute is invented).
    Calibration is pure arithmetic on saved records, so computing it on
    every rerun (before params_key) is cheap.
    """
    ctx = dict(
        source_ok=False, reason=None, per_model={}, ensemble=None,
        ensemble_source=None, n_ensemble_records=0, version="none",
        any_ok=False, ensemble_ok=False, per_model_ok=[],
    )
    if conformal is None:
        ctx["reason"] = "conformal.py is not available in this build"
        return ctx
    bt = st.session_state.get("backtest_weights")
    if not bt:
        ctx["reason"] = "no backtest has been saved yet"
        return ctx
    if bt.get("ticker") != ticker:
        ctx["reason"] = (f"the saved backtest is for {bt.get('ticker')}, "
                         f"not {ticker}")
        return ctx
    if bt.get("test_horizon") is None or int(bt["test_horizon"]) != int(forecast_days):
        ctx["reason"] = (f"the saved backtest horizon is "
                         f"{bt.get('test_horizon')}d, this forecast is "
                         f"{forecast_days}d — calibration measured at one horizon "
                         f"does not transfer to another")
        return ctx
    records = bt.get("calibration_records") or []
    if not records:
        ctx["reason"] = ("the saved backtest predates Phase C and carries no "
                         "calibration records — re-run it and save again")
        return ctx
    try:
        ctx["per_model"] = {
            name: conformal.calibrate_conformal(
                [r for r in records
                 if isinstance(r, dict) and r.get("model") == name])
            for name in selected_models
        }
        ens_records = [
            r for r in (bt.get("ensemble_outer_records") or [])
            if isinstance(r, dict)
            and (r.get("model") == "Weighted Ensemble"
                 or r.get("strategy") == "Weighted Ensemble")
        ]
        ctx["n_ensemble_records"] = len(ens_records)
        min_folds = getattr(conformal, "MIN_CALIBRATION_FOLDS", 8)
        if len(ens_records) >= min_folds:
            ctx["ensemble"] = conformal.calibrate_conformal(ens_records)
            ctx["ensemble_source"] = "Weighted Ensemble outer-fold records"
        else:
            ctx["ensemble_source"] = (
                f"only {len(ens_records)} Weighted Ensemble outer-fold "
                f"record(s) saved (< {min_folds} needed), so the ensemble "
                f"band itself is NOT calibrated; per-model bands are "
                f"calibrated where their own folds allow")
    except Exception as e:  # calibration must never break the forecast
        ctx["reason"] = f"calibration failed: {e}"
        ctx["per_model"], ctx["ensemble"] = {}, None
        return ctx
    ctx["source_ok"] = True
    ctx["per_model_ok"] = [n for n, c in ctx["per_model"].items()
                           if (c or {}).get("status") == "OK"]
    ctx["ensemble_ok"] = bool(ctx["ensemble"]
                              and ctx["ensemble"].get("status") == "OK")
    ctx["any_ok"] = bool(ctx["per_model_ok"] or ctx["ensemble_ok"])
    if not ctx["any_ok"]:
        _reasons = [c.get("reason") for c in ctx["per_model"].values()
                    if (c or {}).get("reason")]
        ctx["reason"] = ("saved folds are too few to calibrate"
                         + (f" ({_reasons[0]})" if _reasons else ""))
    # Version for params_key: ensemble calibration version plus per-model
    # versions, so saving a new calibration always triggers a rerun.
    ctx["version"] = (
        conformal.calibration_version(ctx["ensemble"]),
        tuple((n, conformal.calibration_version(c))
              for n, c in sorted(ctx["per_model"].items())),
    )
    return ctx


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
    page_title="EGX30 Forecaster · Forecast",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)
inject_css()

# ─────────────────────────────────────────────
# SIDEBAR — Forecast options
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">📈 EGX30 FORECASTER</div>', unsafe_allow_html=True)

    # Fixed training window (Train From / Train To controls removed from Advanced Settings)
    start_date = date(2020, 1, 1)
    end_date   = date.today()

    ticker = _pick_ticker()

    forecast_days = st.slider(
        "Forecast Horizon (Trading Days)",
        min_value=1, max_value=30, value=15, step=1,
        help="Maximum forecast horizon is 30 trading days (≈ 6 weeks on the EGX Sun–Thu calendar)."
    )

    st.markdown("---")

    st.markdown('<span style="color:#00c8ff;font-size:11px;letter-spacing:1px;text-transform:uppercase;">Your Market View</span>', unsafe_allow_html=True)
    user_sentiment = st.slider(
        "Market Sentiment", min_value=-1.0, max_value=1.0, value=0.0, step=0.1,
        help="Negative = bearish / crisis. Positive = bullish / rally. 0 = auto from data."
    )
    slabels = {(-1.0,-0.7):"😰 Very Bearish",(-0.7,-0.3):"🔻 Bearish",(-0.3,0.3):"😐 Neutral / Auto",(0.3,0.7):"🔺 Bullish",(0.7,1.01):"🚀 Very Bullish"}
    slabel  = next(v for (lo,hi),v in slabels.items() if lo <= user_sentiment < hi)
    st.markdown(f'<div style="text-align:center;font-size:14px;font-weight:600;color:#e8f4ff;margin-top:-8px;">{slabel}</div>', unsafe_allow_html=True)

    st.markdown("---")

    st.markdown('<span style="color:#ffb830;font-size:11px;letter-spacing:1px;text-transform:uppercase;">⚡ Shock Event</span>', unsafe_allow_html=True)
    enable_shock = st.checkbox("Add a shock scenario", value=False)
    shock_configs = []
    if enable_shock:
        shock_type = st.selectbox("Event Type", [
            "Custom",
            "War / Regional Conflict  (–12%)",
            "EGP Devaluation / CBE Float  (–18%)",
            "Sudden CBE Rate Hike +5%  (–7%)",
            "Market Crash / Panic  (–25%)",
            "Oil Shock –40%  (–8%)",
            "IMF Deal / Policy Support  (+10%)",
        ])
        presets = {
            "Custom":                                 ( 0.00, 1.5, 30),
            "War / Regional Conflict  (–12%)":        (-0.13, 2.5, 45),
            "EGP Devaluation / CBE Float  (–18%)":   (-0.20, 2.2, 60),
            "Sudden CBE Rate Hike +5%  (–7%)":       (-0.07, 1.8, 21),
            "Market Crash / Panic  (–25%)":          (-0.29, 3.0, 30),
            "Oil Shock –40%  (–8%)":                 (-0.08, 1.6, 21),
            "IMF Deal / Policy Support  (+10%)":         (+0.10, 1.5, 14),
        }
        def_mag, def_vm, def_dc = presets[shock_type]
        shock_day = st.slider("When (trading day from today)", 1, forecast_days, min(21, forecast_days))
        if shock_type == "Custom":
            shock_mag = st.number_input("Magnitude, log-return (e.g. −0.16 ≈ −15% price impact)", value=0.0, min_value=-0.60, max_value=0.40, step=0.01)
            vol_mult  = st.number_input("Post-shock volatility multiplier", value=1.5, min_value=1.0, max_value=5.0, step=0.1)
            decay_d   = st.number_input("Volatility decay (days)", value=30, min_value=5, max_value=120, step=5)
        else:
            shock_mag, vol_mult, decay_d = def_mag, def_vm, def_dc
        shock_configs = [{"type": shock_type.split("  ")[0], "day": shock_day,
                          "magnitude": shock_mag, "volatility_multiplier": vol_mult,
                          "decay_days": int(decay_d)}]

    st.markdown("---")

    with st.expander("Advanced Settings"):
        n_paths = st.select_slider("Monte Carlo Paths", options=[200,500,1000,2000], value=1000)

        selected_models = st.multiselect(
            "Active Models",
            ["GBM","GARCH","Jump-Diffusion","ARIMA","Heston","Regime-Switching"],
            default=["GBM","GARCH","Jump-Diffusion","ARIMA","Heston","Regime-Switching"]
        )
        annual_inflation = st.number_input("Annual Inflation % (Egypt CPI)",  min_value=0.0, max_value=100.0, value=25.0,  step=1.0,
                                       help="default value, undated — edit to current CBE/CAPMAS figures")
        risk_free_annual = st.number_input("Risk-Free Rate % (CBE)",          min_value=0.0, max_value=50.0,  value=25.5,  step=0.5,
                                       help="default value, undated — edit to current CBE/CAPMAS figures")
        show_paths       = st.checkbox("Show simulation paths", value=True,
                                       help="Show individual Monte Carlo paths — they go UP and DOWN, showing real uncertainty.")
        seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1,
                               help="Same seed + same inputs = identical forecast (Phase A). "
                                    "Change it to see Monte Carlo variation.")
        conformal_enabled = st.checkbox(
            "Conformal calibration (honest intervals)", value=True,
            help="Correct the P5–P95 / P25–P75 bands using how often they actually "
                 "contained the outcome in a saved Backtest for this ticker at this "
                 "exact horizon (run Backtest, then 'Use these weights in Forecast'). "
                 "It widens bands that missed too often and shrinks bands that were "
                 "needlessly wide. This is an empirical correction from past folds, "
                 "not a guarantee — regime change can still break coverage. "
                 "Off = raw model intervals, uncorrected."
        )

    inflation_daily = annual_inflation / 100.0 / TRADING_DAYS_YEAR

    st.markdown("---")

    st.markdown('<span style="color:#8a5cff;font-size:11px;letter-spacing:1px;text-transform:uppercase;">🔬 Data-Driven Suitability &amp; Stress (Research)</span>', unsafe_allow_html=True)
    use_suitability_weighting = st.checkbox(
        "Use suitability + performance ensemble weighting", value=False,
        help="Score_i = alpha*Performance_i + beta*Suitability_i (shrunk toward equal weight by "
             "gamma). Performance_i requires a saved Backtest run for this ticker — if none is "
             "available, this falls back to the existing equal/backtest-weights behavior."
    )
    with st.expander("Advanced / Research Settings"):
        st.caption("These only take effect when 'Use suitability + performance ensemble weighting' above is checked.")
        col_a, col_b = st.columns(2)
        with col_a:
            alpha_override = st.slider("alpha (Performance weight)", 0.0, 1.0, DEFAULT_ALPHA, 0.05,
                                        help="Score_i = alpha*Performance_i + beta*Suitability_i, alpha+beta=1.")
        beta_override = round(1.0 - alpha_override, 2)
        with col_b:
            st.metric("beta (Suitability weight)", f"{beta_override:.2f}")
        gamma_override = st.slider("gamma (shrinkage toward equal weight)", 0.0, 1.0, DEFAULT_GAMMA, 0.05,
                                    help="w_final = gamma*w_data + (1-gamma)*(1/N). Higher gamma = trust the "
                                         "data-driven weights more; lower gamma = pull harder toward equal weight.")
        jump_z_override = st.slider("Jump detection threshold (MAD z-score)", 2.0, 6.0, DEFAULT_JUMP_Z_THRESHOLD, 0.1,
                                     help="Robust MAD-based jump-detection threshold used by diagnostics.py and "
                                          "Jump-Diffusion calibration. Lower = more returns flagged as jumps.")
        sim_preset = st.select_slider(
            "Simulation resolution", options=list(SIMULATION_PRESETS.keys()),
            value=DEFAULT_SIMULATION_PRESET,
            help="Quick (10k-25k paths) for fast iteration, Standard (50k) for normal use, "
                 "Research (100k+) for final numbers. This overrides the Monte Carlo Paths "
                 "slider above when suitability + performance weighting is enabled."
        )

    st.markdown("---")
    run = st.button("▶  RUN FORECAST", use_container_width=True)
    if run:
        st.session_state["has_run"] = True
        for k in ["results","prices","future_dates","ticker_used","params_used",
                  "data_metadata","data_volume"]:
            st.session_state.pop(k, None)

# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown(f"""
<div class="hero-wrap">
  <div class="hero-badge">⬡ EGX30 STOCHASTIC FORECASTER · v10.0</div>
  <div class="hero-title">Egyptian Market Intelligence</div>
  <div class="hero-sub">
    GBM · GJR-GARCH (skew-t) · Jump-Diffusion · ARIMA · Heston · Regime-Switching · Ensemble<br>
    Regime-Aware · Drift-Decay · Nominal Price Path (Real Return Shown Separately) · Shock-Scenario Ready<br>
    Statistical / stochastic models — not financial advice
  </div>
  <div class="hero-ticker">◉ {EGX30.get(ticker, ticker)}  ({ticker})</div>
</div>
""", unsafe_allow_html=True)

# Phase C: what calibration is available for this ticker/horizon. Computed
# before params_key (cheap arithmetic on saved fold records) so toggling
# calibration or saving a new backtest calibration triggers a rerun.
_conf_ctx = _conformal_context(ticker, forecast_days, selected_models)


def _conformal_unavailable_notice():
    """Clear next step when calibration is on but cannot be applied.
    Never auto-runs a backtest — that is minutes of compute the user
    must choose to start."""
    st.info(
        f"🎯 Conformal calibration is ON but unavailable for {ticker} at "
        f"{forecast_days}d ({_conf_ctx.get('reason') or 'no calibration source'}). "
        f"Run Backtest for this ticker at {forecast_days}d horizon and click "
        f"'Use these weights in Forecast' — then this page will correct its "
        f"intervals from those folds. Until then, bands shown are the raw, "
        f"uncalibrated model intervals."
    )
    try:
        st.page_link("pages/3_🧪_Backtest.py", label="Open Backtest", icon="🧪")
    except Exception:
        pass  # page_link is a convenience, never a blocker


# ─────────────────────────────────────────────
# IDLE STATE
# ─────────────────────────────────────────────
if not st.session_state.get("has_run", False):
    st.markdown("""
    <div class="info-banner">
      ◆ Pick a stock, set your market view (bearish / neutral / bullish), then press <b>RUN FORECAST</b><br>
      ◆ The model auto-detects whether the stock is in a bull or bear regime — your sentiment slider overrides it<br>
      ◆ Use the Shock Event panel to simulate wars, devaluations, or rate hikes<br>
      ◆ Advanced Settings lets you control training dates, number of simulations, and Egypt macro rates<br>
      ◆ Conformal calibration (Advanced Settings, on by default) corrects the interval bands from a
      saved Backtest at the same ticker and horizon — an empirical correction, not a guarantee
    </div>
    """, unsafe_allow_html=True)
    if conformal_enabled and not _conf_ctx["any_ok"]:
        _conformal_unavailable_notice()
    st.stop()

# ─────────────────────────────────────────────
# GUARD
# ─────────────────────────────────────────────
if not selected_models:
    st.error("Select at least one model in Advanced Settings.")
    st.stop()

# Phase A: params_key includes the seed and the saved backtest-weights
# version (so newly saved weights actually take effect), and excludes
# display-only toggles (show_paths) that must not trigger a re-simulation.
_bt_for_key = st.session_state.get("backtest_weights")
_bt_version = (str(_bt_for_key.get("computed_at")), _bt_for_key.get("ticker"),
               _bt_for_key.get("n_folds"), _bt_for_key.get("test_horizon")) \
    if _bt_for_key else None
params_key = (str(start_date), str(end_date), forecast_days, n_paths,
              tuple(selected_models), user_sentiment, annual_inflation,
              risk_free_annual, str(shock_configs), int(seed), _bt_version,
              use_suitability_weighting, alpha_override, gamma_override,
              jump_z_override, sim_preset,
              # Phase C: toggling calibration, or saving a new calibration
              # (version hash changes), must rerun — otherwise the page
              # would keep showing the previous bands.
              bool(conformal_enabled),
              _conf_ctx["version"] if conformal_enabled else "off")

needs = (run
         or "results" not in st.session_state
         or st.session_state.get("ticker_used") != ticker
         or st.session_state.get("params_used") != params_key)

if needs:
    with st.spinner("Fetching price data…"):
        prices, data_metadata = load_data_with_metadata(
            ticker, start_date, end_date, live=True)
    data_volume = _metadata_volume(data_metadata)

    data_ok, data_errors, data_warnings = validate_price_data(prices, requested_models=selected_models)
    if not data_ok:
        for e in data_errors:
            st.error(e)
        st.stop()
    for w in data_warnings:
        st.warning(w)

    funcs = {
        "GBM":            run_gbm,
        "GARCH":          run_garch,
        "Jump-Diffusion": run_jump_diffusion,
        "ARIMA":          run_arima,
        "Heston":         run_heston,
        "Regime-Switching": run_regime_switching,
    }

    active_n_paths = SIMULATION_PRESETS[sim_preset] if use_suitability_weighting else n_paths

    results = {}
    _canonical = ["GBM", "GARCH", "Jump-Diffusion", "ARIMA", "Heston",
                  "Regime-Switching"]
    _seed_children = np.random.SeedSequence(int(seed)).spawn(len(_canonical))
    prog    = st.progress(0, text="Running models…")
    for i, name in enumerate(selected_models):
        prog.progress(i / len(selected_models), text=f"Running {name}…")
        res, regime_detected = funcs[name](
            prices, forecast_days, active_n_paths,
            inflation_daily, user_sentiment, shock_configs,
            rng=np.random.default_rng(_seed_children[_canonical.index(name)]),
        )
        res["regime"] = regime_detected
        results[name] = res

    prog.progress(1.0, text="Building ensemble…")

    suitability_scores = None
    performance_scores = None
    model_roles = None
    stress_episodes_detected = []
    suitability_note = None
    roles_provisional = False

    if len(results) > 1:
        bt_state = st.session_state.get("backtest_weights")
        bt_weights = bt_state["weights"] if (bt_state and bt_state.get("ticker") == ticker) else None

        if use_suitability_weighting:
            diag = diagnostics_cached(ticker, prices, jump_z_threshold=jump_z_override)
            suitability_scores = suitability_cached(ticker, prices, jump_z_threshold=jump_z_override)
            stress_episodes_detected = stress_episodes_cached(ticker, prices)
            model_roles = ModelRoleClassifier.classify(
                suitability_scores,
                {},  # no performance yet: suitability-only (provisional) roles
            )

            bt_metrics = bt_state.get("metrics") if (bt_state and bt_state.get("ticker") == ticker) else None
            if bt_metrics:
                _detailed = compute_performance_scores_detailed(bt_metrics)
                # Neutral-50 unknown scores must not masquerade as real
                # out-of-sample performance (Phase B known flag).
                if _detailed and all(v.get("known") for v in _detailed.values()):
                    performance_scores = compute_performance_scores(bt_metrics)

            active_names = [n for n in results if n != "Ensemble"]
            suit_aligned = {n: suitability_scores.get(n, 5.0) for n in active_names}
            if performance_scores and all(n in performance_scores for n in active_names):
                perf_aligned = {n: performance_scores[n] for n in active_names}
                model_roles = ModelRoleClassifier.classify(suit_aligned, perf_aligned)
                results["Ensemble"] = build_ensemble(
                    results, suitability=suit_aligned, performance=perf_aligned,
                    alpha=alpha_override, beta=beta_override, gamma=gamma_override,
                    # Phase C pooled-path ensemble: seeded so the pooled
                    # mixture is reproducible for a given seed.
                    rng=np.random.default_rng(
                        np.random.SeedSequence([int(seed), 999])),
                )
            else:
                roles_provisional = True  # roles used placeholder performance=50
                suitability_note = (
                    "Suitability computed, but no saved Backtest run was found for "
                    f"{ticker} — Performance_i is unavailable, so the ensemble fell back to "
                    "backtest/equal weighting. Run the Backtest page for this ticker and click "
                    "'Use these weights in Forecast' to enable full data-driven weighting."
                )
                results["Ensemble"] = build_ensemble(
                    results, weights=bt_weights,
                    rng=np.random.default_rng(
                        np.random.SeedSequence([int(seed), 999])))
        else:
            results["Ensemble"] = build_ensemble(
                results, weights=bt_weights,
                rng=np.random.default_rng(
                    np.random.SeedSequence([int(seed), 999])))

        results["Ensemble"]["regime"] = results[selected_models[0]]["regime"]

    # ── Phase C: conformal calibration ──────────────────────────────
    # Applied AFTER models + ensemble are built, only when the toggle is
    # on and a matching saved backtest supplied calibration records.
    # apply_conformal_result returns a new dict (raw terminal interval
    # recorded on it); insufficient calibrations leave bands unchanged.
    conformal_info = dict(
        enabled=bool(conformal_enabled),
        source_ok=bool(_conf_ctx["source_ok"]),
        reason=_conf_ctx.get("reason"),
        ensemble_source=_conf_ctx.get("ensemble_source"),
        n_ensemble_records=_conf_ctx.get("n_ensemble_records", 0),
        per_model_ok=list(_conf_ctx.get("per_model_ok") or []),
        ensemble_ok=bool(_conf_ctx.get("ensemble_ok")),
        any_applied=False,
    )
    if conformal_enabled and conformal is not None and _conf_ctx["source_ok"]:
        for _name in list(results):
            _cal = (_conf_ctx["ensemble"] if _name == "Ensemble"
                    else _conf_ctx["per_model"].get(_name))
            if _cal is None:
                if _name == "Ensemble":
                    # Not enough Weighted Ensemble outer records: say so
                    # on the result itself instead of silently leaving
                    # the ensemble band raw.
                    results[_name] = dict(results[_name])
                    results[_name]["conformal"] = dict(
                        status="INSUFFICIENT",
                        reason=_conf_ctx.get("ensemble_source"),
                        n_calibration=_conf_ctx.get("n_ensemble_records", 0),
                        method="interval", half_life_folds=12.0,
                        interval_deltas={}, quantile_shifts={},
                    )
                    _term = {k: float(results[_name][k][-1])
                             for k in ("p5", "median", "p95")
                             if results[_name].get(k) is not None}
                    results[_name]["raw_terminal_interval"] = _term
                    results[_name]["calibrated_terminal_interval"] = dict(_term)
                continue
            _raw_p5 = (np.asarray(results[_name]["p5"], dtype=float).copy()
                       if _name == "Ensemble"
                       and results[_name].get("p5") is not None else None)
            _raw_p95 = (np.asarray(results[_name]["p95"], dtype=float).copy()
                        if _name == "Ensemble"
                        and results[_name].get("p95") is not None else None)
            results[_name] = conformal.apply_conformal_result(
                results[_name], _cal)
            if _cal.get("status") == "OK":
                conformal_info["any_applied"] = True
                if _name == "Ensemble" and _raw_p5 is not None:
                    # Keep the raw band for the chart's dashed overlay.
                    results[_name]["raw_p5"] = _raw_p5
                    results[_name]["raw_p95"] = _raw_p95
    prog.empty()

    # egx_bdate_range is strictly AFTER its start (Phase E calendar), so
    # pass the last price date itself — adding a day here would skip the
    # first forecast trading day.
    last_price_date = prices.index[-1]
    future_dates = egx_bdate_range(
        start=last_price_date,
        periods=forecast_days
    )

    # Exact real-world moment this forecast was generated (Cairo time)
    generated_at = cairo_now()

    st.session_state.update(dict(
        results=results, prices=prices, future_dates=future_dates,
        ticker_used=ticker, params_used=params_key, generated_at=generated_at,
        suitability_scores=suitability_scores, performance_scores=performance_scores,
        model_roles=model_roles, stress_episodes_detected=stress_episodes_detected,
        suitability_note=suitability_note, roles_provisional=roles_provisional,
        data_metadata=data_metadata, data_volume=data_volume,
        seed_used=int(seed), active_n_paths_used=int(active_n_paths),
        conformal_info=conformal_info,
    ))
else:
    results      = st.session_state["results"]
    prices       = st.session_state["prices"]
    data_metadata = st.session_state.get("data_metadata")
    data_volume   = st.session_state.get("data_volume")
    future_dates = st.session_state["future_dates"]
    generated_at = st.session_state["generated_at"]
    suitability_scores       = st.session_state.get("suitability_scores")
    performance_scores       = st.session_state.get("performance_scores")
    model_roles               = st.session_state.get("model_roles")
    stress_episodes_detected  = st.session_state.get("stress_episodes_detected", [])
    suitability_note          = st.session_state.get("suitability_note")
    roles_provisional         = st.session_state.get("roles_provisional", False)
    conformal_info            = st.session_state.get("conformal_info") or dict(
        enabled=bool(conformal_enabled), source_ok=bool(_conf_ctx["source_ok"]),
        reason=_conf_ctx.get("reason"),
        ensemble_source=_conf_ctx.get("ensemble_source"),
        n_ensemble_records=_conf_ctx.get("n_ensemble_records", 0),
        per_model_ok=list(_conf_ctx.get("per_model_ok") or []),
        ensemble_ok=bool(_conf_ctx.get("ensemble_ok")), any_applied=False)

render_data_banner(prices, ticker, volume=data_volume, metadata=data_metadata)

# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
S0  = float(prices.iloc[-1])
ens = results.get("Ensemble", results[list(results.keys())[-1]])

exp_price = float(ens["mean"][-1])
exp_ret   = (exp_price - S0) / S0 * 100
# Pro-rate annual CPI down to the actual forecast horizon (compounded, via the
# Fisher relation), then apply it once. Previously this subtracted the FULL
# annual inflation rate from a horizon-limited (e.g. 15-trading-day) nominal
# return — at 25% annual CPI that made a genuine +4% nominal forecast display
# as -21% "real", which is not a defensible number.
inflation_horizon_pct = ((1.0 + annual_inflation / 100.0) ** (forecast_days / TRADING_DAYS_YEAR) - 1.0) * 100.0
real_ret  = ((1.0 + exp_ret / 100.0) / (1.0 + inflation_horizon_pct / 100.0) - 1.0) * 100.0
prob_loss = float(ens["prob_loss"])
prob_gain = 1.0 - prob_loss
vol_ann   = float(ens["sigma"]) * np.sqrt(TRADING_DAYS_YEAR) * 100
rf_daily  = risk_free_annual / 100.0 / TRADING_DAYS_YEAR
sharpe    = (float(ens["mu"]) - rf_daily) / max(float(ens["sigma"]), 1e-8) * np.sqrt(TRADING_DAYS_YEAR)
regime    = ens.get("regime", "neutral")

signal, sig_cls = signal_label(exp_ret, prob_loss, horizon_days=forecast_days)

regime_html = {
    "bull":    '<span class="regime-badge regime-bull">🟢 BULL REGIME</span>',
    "bear":    '<span class="regime-badge regime-bear">🔴 BEAR REGIME</span>',
    "neutral": '<span class="regime-badge regime-neutral">🟡 NEUTRAL REGIME</span>',
}[regime]

if shock_configs:
    cfg = shock_configs[0]
    pct = (np.exp(cfg["magnitude"]) - 1) * 100
    arr = "▼" if pct < 0 else "▲"
    st.markdown(f"""
    <div class="shock-banner">
      ⚡ SHOCK ACTIVE — <b>{cfg['type']}</b> · Day {cfg['day']} · {arr} {abs(pct):.0f}% impact
      · {cfg['volatility_multiplier']:.1f}× elevated volatility decaying over {cfg['decay_days']} days
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# STRESS UI SEPARATION (implementation_plan_v5_final.md, Forecast page section):
# Panel 1 — Historical Model Relevance: purely data-derived, never changes with
#           the shock scenario above.
# Panel 2 — Current Stress Scenario: the user's chosen "what if" assumption,
#           shown separately so the two are never conflated.
# Only rendered when suitability data has actually been computed (i.e. the
# 'Use suitability + performance ensemble weighting' toggle was on for this run).
# ─────────────────────────────────────────────
if suitability_scores:
    panel1, panel2 = st.columns(2)
    with panel1:
        st.markdown("**📊 Historical Model Relevance** — *derived from this stock's own price history, independent of any scenario*")
        role_order = {"PRIMARY": 0, "SUPPORTING": 1, "BASELINE": 2, "LOW RELEVANCE": 3, "EXCLUDED": 4}
        def _role_str(mname):
            r = (model_roles or {}).get(mname)
            return r.value if r is not None else "LOW RELEVANCE"
        rows = sorted(suitability_scores.items(), key=lambda kv: role_order.get(_role_str(kv[0]), 5))
        for mname, score in rows:
            role = model_roles.get(mname) if model_roles else None
            role_str = role.value if hasattr(role, "value") else str(role or "—")
            st.markdown(f"`{mname:<16}` **{score:.0f}**/100 · {role_str}")
        st.caption(
            "GBM and ARIMA are always BASELINE for stress purposes — they don't structurally "
            "model volatility clustering, stochastic volatility, or jumps, not because they're "
            "excluded from consideration. See the Diagnostics page for full detail."
        )
    with panel2:
        st.markdown("**⚡ Current Stress Scenario** — *this run's assumption, not a prediction*")
        if shock_configs:
            cfg = shock_configs[0]
            st.markdown(f"`Shock magnitude` **{(np.exp(cfg['magnitude'])-1)*100:+.0f}%** price impact — SCENARIO_ASSUMPTION")
            st.markdown(f"`Volatility multiplier` **{cfg['volatility_multiplier']:.1f}x** — SCENARIO_ASSUMPTION")
            st.markdown(f"`Decay window` **{cfg['decay_days']} days** — SCENARIO_ASSUMPTION")
        else:
            st.markdown("*No shock scenario active — showing the unstressed baseline forecast.*")
        if stress_episodes_detected:
            worst = max(stress_episodes_detected, key=lambda e: e.stress_score)
            st.caption(
                f"Worst historically detected stress episode for {ticker}: {worst.start_date} → "
                f"{worst.end_date} ({worst.duration} days, {worst.maximum_drawdown:.1%} drawdown). "
                f"HISTORICAL_ESTIMATE — see the Diagnostics page for all detected episodes."
            )
        else:
            st.caption("No historical stress episode was detected in this stock's available history.")

weight_source = ens.get("weight_source", "equal")
if weight_source == "suitability_performance":
    weight_html = '<span class="badge-success" style="margin-left:8px;">🔬 DATA-DRIVEN ENSEMBLE (Suitability + Performance)</span>'
elif weight_source == "backtest":
    weight_html = '<span class="badge-success" style="margin-left:8px;">🧪 BACKTEST-WEIGHTED ENSEMBLE</span>'
else:
    weight_html = ('<span class="badge-neutral" style="margin-left:8px;">⚖ EQUAL-WEIGHTED ENSEMBLE '
                    '(run Backtest for data-driven weights)</span>')
st.markdown(regime_html + weight_html, unsafe_allow_html=True)
# Phase B: provenance of the saved backtest weights/metrics for this ticker,
# so the ensemble's evidence base (and its horizon) is visible, not implicit.
_bt_active = st.session_state.get("backtest_weights")
if _bt_active and _bt_active.get("ticker") == ticker:
    _bt_computed = _bt_active.get("computed_at")
    _bt_computed_str = (_bt_computed.strftime("%d %b %Y, %H:%M Cairo")
                        if hasattr(_bt_computed, "strftime") else str(_bt_computed))
    _bt_caption = (f"🧪 Backtest weights for {ticker}: computed {_bt_computed_str} · "
                   f"{_bt_active.get('n_folds', '?')} folds × "
                   f"{_bt_active.get('test_horizon', '?')}d horizon")
    if _bt_active.get("seed") is not None:
        _bt_caption += f" · seed {_bt_active['seed']}"
    _bt_oos = _bt_active.get("ensemble_oos") or {}
    if _bt_oos.get("n_outer_folds") is not None:
        _bt_caption += f" · ensemble OOS check on {_bt_oos['n_outer_folds']} outer folds"
    st.caption(_bt_caption)
    if (_bt_active.get("test_horizon") is not None
            and int(_bt_active["test_horizon"]) != int(forecast_days)):
        st.warning(
            f"⚠️ Horizon mismatch: these weights/performance scores were measured at a "
            f"{_bt_active['test_horizon']}-day backtest horizon, but this forecast is "
            f"{forecast_days} days. Model rankings can change with horizon — re-run the "
            f"Backtest page at {forecast_days} days before trusting the weighting here."
        )
# ── Phase C display: calibration status, ensemble method, raw vs calibrated ──
_ens_method = ens.get("ensemble_method") if "Ensemble" in results else None
_ens_method_label = {
    "pooled_mixture": "pooled-path mixture (model paths pooled in proportion "
                      "to their weights, then quantiles taken — preserves "
                      "between-model disagreement in the band width)",
    "vincentization_fallback": "quantile averaging / Vincentization fallback "
                               "(weighted average of model quantiles — "
                               "typically narrower than a pooled mixture)",
}.get(_ens_method, _ens_method)
_ens_cal = ens.get("conformal") if isinstance(ens.get("conformal"), dict) else None
_ens_cal_ok = bool(_ens_cal and _ens_cal.get("status") == "OK")
_raw_term = ens.get("raw_terminal_interval") or {}
_cal_term = ens.get("calibrated_terminal_interval") or {}
if not _raw_term and ens.get("p5") is not None:
    _raw_term = {"p5": float(ens["p5"][-1]),
                 "median": float(ens["median"][-1]) if ens.get("median") is not None else None,
                 "p95": float(ens["p95"][-1])}
    _cal_term = dict(_raw_term)

# Single source for the .txt summary and the PDF (run_config["conformal"]).
_conf_report = dict(
    enabled=bool(conformal_info.get("enabled")),
    status=("DISABLED" if not conformal_info.get("enabled") else
            "CALIBRATED" if _ens_cal_ok else
            "PARTIAL" if conformal_info.get("any_applied") else
            "UNAVAILABLE"),
    reason=conformal_info.get("reason"),
    ensemble_source=conformal_info.get("ensemble_source"),
    ensemble_method=_ens_method,
    ensemble_calibrated=_ens_cal_ok,
    per_model_calibrated=list(conformal_info.get("per_model_ok") or [])
        if conformal_info.get("any_applied") else [],
    n_calibration=(_ens_cal or {}).get("n_calibration"),
    n_ensemble_records=conformal_info.get("n_ensemble_records"),
    date_start=(_ens_cal or {}).get("date_start"),
    date_end=(_ens_cal or {}).get("date_end"),
    method=(_ens_cal or {}).get("method"),
    half_life_folds=(_ens_cal or {}).get("half_life_folds"),
    interval_deltas=dict((_ens_cal or {}).get("interval_deltas") or {}),
    raw_terminal_interval=dict(_raw_term),
    calibrated_terminal_interval=dict(_cal_term),
    horizon=forecast_days,
)

if _ens_method_label:
    st.caption(f"🧮 Ensemble method: {_ens_method_label}.")
if not conformal_info.get("enabled"):
    st.caption(
        "🎯 Conformal calibration is OFF (Advanced Settings) — interval bands are "
        "the raw model intervals, not corrected for how often they missed in the "
        "backtest. Nominal 90% need not cover 90% of outcomes."
    )
elif not conformal_info.get("any_applied"):
    _conformal_unavailable_notice()
else:
    _bits = []
    if _ens_cal_ok:
        _subject = "ensemble" if "Ensemble" in results else "single selected model"
        _source = (conformal_info.get('ensemble_source') or 'outer-fold records') \
            if "Ensemble" in results else "backtest fold records"
        _bits.append(
            f"{_subject} calibrated from {_ens_cal.get('n_calibration')} "
            f"{_source} "
            f"({_ens_cal.get('date_start')} → {_ens_cal.get('date_end')}), "
            f"method {_ens_cal.get('method')} "
            f"({'interval-delta conformal — one symmetric widening/shrinking per band; per-quantile shifts are an option in code, not the default' if _ens_cal.get('method') == 'interval' else 'per-quantile shifts'}), "
            f"recency half-life "
            f"{_ens_cal.get('half_life_folds')} folds, "
            f"Δ90 {_conf_delta_str(_ens_cal)}")
    else:
        _bits.append(
            "ensemble band itself is NOT calibrated "
            f"({conformal_info.get('ensemble_source') or 'no ensemble calibration'})")
    if _conf_report["per_model_calibrated"]:
        _bits.append("per-model bands calibrated: "
                     + ", ".join(_conf_report["per_model_calibrated"]))
    st.caption(
        "🎯 Conformal calibration applied — " + "; ".join(_bits) + ". "
        "This is an empirical correction measured on past backtest folds, not a "
        "coverage guarantee: the textbook guarantee needs exchangeability, which "
        "markets violate under regime change, and calibration n is small. "
        "Terminal-horizon deltas are scaled by √(t/H) for earlier days "
        "(approximation), and ensemble outer records are Vincentized while the "
        "live ensemble pools paths, so ensemble deltas transfer approximately."
    )
    if _ens_cal_ok and _conf_finite(_raw_term.get("p5")) \
            and _conf_finite(_cal_term.get("p5")):
        st.caption(
            f"Ensemble terminal 90% interval at {forecast_days}d — "
            f"raw (pre-calibration): {_raw_term['p5']:.2f} – {_raw_term['p95']:.2f} EGP · "
            f"calibrated: {_cal_term['p5']:.2f} – {_cal_term['p95']:.2f} EGP "
            f"(median {_cal_term.get('median'):.2f} EGP)."
            if _conf_finite(_cal_term.get("median")) else
            f"Ensemble terminal 90% interval at {forecast_days}d — "
            f"raw (pre-calibration): {_raw_term['p5']:.2f} – {_raw_term['p95']:.2f} EGP · "
            f"calibrated: {_cal_term['p5']:.2f} – {_cal_term['p95']:.2f} EGP."
        )

if suitability_note:
    st.info(f"ℹ️ {suitability_note}")
if roles_provisional and suitability_scores:
    st.warning("⚠️ Model roles are PROVISIONAL — suitability only. No saved backtest "
               "performance was available, so PRIMARY/SUPPORTING labels do not reflect "
               "out-of-sample performance.")
for _mname, _r in results.items():
    if _mname != "Ensemble" and _r.get("fallback_reason"):
        st.warning(f"⚠️ {_mname}: {_r.get('status', 'fallback active')} "
                   f"(actually ran: {_r.get('model_actual', '?')})")
if ens.get("excluded_models"):
    st.warning(f"⚠️ Ensemble excluded fallback duplicate(s) {ens['excluded_models']} "
               f"because the real model was present; weights renormalised.")

ret_color  = "pos" if exp_ret >= 0 else "neg"
real_color = "pos" if real_ret >= 0 else "neg"
arr        = "▲" if exp_ret >= 0 else "▼"

last_price_str = prices.index[-1].strftime("%d %b %Y")

st.markdown(f"""
<div class="metric-grid">
  <div class="mc mc-c">
    <div class="mc-label">Current Price · {last_price_str}</div>
    <div class="mc-val">{S0:.2f}</div>
    <div class="mc-sub neu">EGP · Last Close</div>
  </div>
  <div class="mc mc-g">
    <div class="mc-label">Ensemble mean (simulated) · {forecast_days}d</div>
    <div class="mc-val">{exp_price:.2f}</div>
    <div class="mc-sub {ret_color}">{arr} {abs(exp_ret):.1f}% nominal · {real_ret:+.1f}% real</div>
  </div>
  <div class="mc mc-a">
    <div class="mc-label">Share of paths ending above / below last close</div>
    <div class="mc-val">{prob_gain*100:.0f}% / {prob_loss*100:.0f}%</div>
    <div class="mc-sub neu">Simulated paths at the {forecast_days}-day horizon</div>
  </div>
  <div class="mc mc-p">
    <div class="mc-label">Descriptive label · Model-Implied Sharpe</div>
    <div class="mc-val" style="font-size:17px;">{signal}</div>
    <div class="mc-sub neu">Sharpe {sharpe:.2f} (model-implied, not backtested) · Ann. vol {vol_ann:.1f}%</div>
  </div>
</div>
""", unsafe_allow_html=True)

st.caption(signal_thresholds_text(forecast_days))

down_pct = prob_loss * 100
up_pct   = prob_gain * 100
st.markdown(f"""
<div class="prob-bar-wrap">
  <div class="prob-bar-title">Share of simulated paths ending above vs below last close</div>
  <div class="prob-bar">
    <div class="prob-down" style="width:{down_pct:.0f}%"></div>
    <div class="prob-up"   style="width:{up_pct:.0f}%"></div>
  </div>
  <div class="prob-labels">
    <span class="neg">▼ Below last close: {down_pct:.1f}%</span>
    <span class="pos">▲ Above last close: {up_pct:.1f}%</span>
  </div>
</div>
""", unsafe_allow_html=True)

# Historical VaR/CVaR — computed ONCE here (metrics.historical_var_cvar)
# and reused by the Risk tab, the .txt summary and the PDF risk rows, so
# all three always show the same numbers with the same sign convention:
# p5_return is the (usually negative) 5th-percentile daily log return;
# var95_loss / cvar95_loss are positive loss magnitudes (fractions).
_lr_hist = np.log(prices / prices.shift(1)).dropna()
_hist_var = historical_var_cvar(_lr_hist)
_hist_start = _lr_hist.index[0].strftime("%d %b %Y") if len(_lr_hist) else "n/a"
_hist_end = _lr_hist.index[-1].strftime("%d %b %Y") if len(_lr_hist) else "n/a"
_var95_label = (f"Historical 1-day VaR 95% (5th percentile of daily log "
                f"returns, {_hist_start}–{_hist_end})")
_cvar95_label = (f"Historical 1-day CVaR 95% (daily; average loss on the "
                 f"worst ~5% of days, {_hist_start}–{_hist_end})")
_var99_pct = float(_hist_var["p1_return"]) * 100

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈  Forecast", "📊  Model Comparison", "📉  Risk", "📋  Data Table"
])

# ── TAB 1: FORECAST CHART ─────────────────────
with tab1:
    st.markdown(
        f'<div style="font-size:11px;color:#5a7a99;margin-bottom:10px;">'
        f'🕒 Forecast generated on <b style="color:#e8f4ff;">{generated_at.strftime("%d %b %Y, %H:%M:%S")} Cairo</b>'
        f' &nbsp;·&nbsp; projecting <b style="color:#e8f4ff;">{forecast_days} trading days</b> forward'
        f' from the last close ({prices.index[-1].strftime("%d %b %Y")}) '
        f'to <b style="color:#e8f4ff;">{future_dates[-1].strftime("%d %b %Y")}</b>.</div>',
        unsafe_allow_html=True
    )

    # ── Custom legend chips (replaces cluttered Plotly legend) ──
    chip_html = '<div class="legend-row">'
    for nm, clr in MODEL_COLORS.items():
        if nm in results:
            style = "solid" if nm == "Ensemble" else "dashed"
            chip_html += f'<div class="legend-chip"><div class="legend-dash" style="background:{clr};"></div>{nm}</div>'
    chip_html += '</div>'
    st.markdown(chip_html, unsafe_allow_html=True)

    fig = go.Figure()

    # ── Individual MC paths (shown UNDER bands so they don't clutter) ──
    if show_paths:
        for nm, res in results.items():
            if nm == "Ensemble" or "paths" not in res:
                continue
            c = MODEL_COLORS.get(nm, "#888")
            n_show = min(25, res["paths"].shape[1])   # 25 per model = readable
            for j in range(n_show):
                fig.add_trace(go.Scatter(
                    x=future_dates, y=res["paths"][:, j],
                    mode="lines",
                    line=dict(color=c, width=0.6),
                    showlegend=False, hoverinfo="skip",
                    opacity=0.25
                ))

    # ── IQR bands per model ──
    for nm, res in results.items():
        if nm == "Ensemble":
            continue
        c = MODEL_COLORS.get(nm, "#888")
        r, g, b = _hex_to_rgb(c)
        fig.add_trace(go.Scatter(
            x=list(future_dates) + list(future_dates[::-1]),
            y=list(res["p75"])   + list(res["p25"][::-1]),
            fill="toself",
            fillcolor=f"rgba({r},{g},{b},0.07)",
            line=dict(width=0),
            name=f"{nm} IQR",
            showlegend=False, hoverinfo="skip"
        ))

    # ── Ensemble 90% prediction interval (P5–P95) ──
    if "Ensemble" in results:
        ec   = MODEL_COLORS["Ensemble"]
        er2, eg2, eb2 = _hex_to_rgb(ec)
        fig.add_trace(go.Scatter(
            x=list(future_dates) + list(future_dates[::-1]),
            y=list(ens["p95"])   + list(ens["p5"][::-1]),
            fill="toself",
            fillcolor=f"rgba({er2},{eg2},{eb2},0.10)",
            line=dict(width=0),
            name="Ensemble 90% prediction interval (P5–P95)",
            showlegend=False, hoverinfo="skip"
        ))

    # ── Phase C: raw (pre-calibration) ensemble P5/P95 as faint dashed
    # lines, so the size/direction of the conformal correction is visible
    # against the calibrated shaded band above. ──
    _has_raw_band = bool(
        _ens_cal_ok and ens.get("raw_p5") is not None
        and ens.get("raw_p95") is not None)
    if _has_raw_band:
        for _raw_arr, _show in ((ens["raw_p5"], True), (ens["raw_p95"], False)):
            fig.add_trace(go.Scatter(
                x=future_dates, y=_raw_arr,
                mode="lines",
                line=dict(color="rgba(148,163,184,0.75)", width=1.2, dash="dash"),
                name="Raw 90% band (pre-calibration)",
                showlegend=_show, hoverinfo="skip",
            ))

    # ── Mean lines (drawn LAST so they appear on top) ──
    for nm, res in results.items():
        c     = MODEL_COLORS.get(nm, "#888")
        is_ens = nm == "Ensemble"
        fig.add_trace(go.Scatter(
            x=future_dates, y=res["mean"],
            name=nm,
            mode="lines",
            line=dict(color=c, width=3 if is_ens else 1.8,
                      dash="solid" if is_ens else "dash"),
            showlegend=False,   # we use custom legend chips above
            hovertemplate=f"%{{x|%d %b %Y}}<br><b>%{{y:.2f}} EGP</b><extra>{nm} Mean</extra>"
        ))

    # Last-close reference line
    fig.add_hline(
        y=S0,
        line_color="rgba(255,255,255,0.20)", line_dash="dot",
        annotation_text=f"Last close {S0:.2f} EGP",
        annotation_position="right",
        annotation_font_color="rgba(255,255,255,0.45)",
        annotation_font_size=10
    )

    # Shock vertical line
    if shock_configs:
        si = min(shock_configs[0]["day"] - 1, len(future_dates) - 1)
        fig.add_vline(
            x=future_dates[si].timestamp() * 1000,
            line_color="#ffb830", line_dash="dash", line_width=1.5,
            annotation_text=f"⚡ {shock_configs[0]['type'][:28]}",
            annotation_font_color="#ffb830", annotation_font_size=10
        )

    # ── Forecast-only x-axis range (no historical dates shown here) ──
    x_start = (future_dates[0]  - pd.Timedelta(days=1)).to_pydatetime()
    x_end   = (future_dates[-1] + pd.Timedelta(days=1)).to_pydatetime()

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#020408",
        plot_bgcolor="#070d16",
        height=580,
        margin=dict(l=16, r=24, t=48, b=16),
        title=dict(
            text=f"<b>{EGX30.get(ticker,ticker)}</b> ({ticker})  ·  "
                 f"{forecast_days}-Trading-Day Forecast  →  {future_dates[-1].strftime('%d %b %Y')}",
            font=dict(size=13, color="#94a3b8"), x=0
        ),
        # Legend handled by chips above; only the Phase C raw-band overlay
        # gets a Plotly legend entry (its traces are the only showlegend ones).
        showlegend=_has_raw_band,
        legend=dict(font=dict(size=10, color="#94a3b8"),
                    bgcolor="rgba(2,4,8,0.55)", x=0.01, y=0.99),
        xaxis=dict(
            range=[x_start, x_end],
            gridcolor="rgba(255,255,255,0.04)",
            tickformat="%d %b",
            tickfont=dict(size=11),
            showspikes=True,
            spikecolor="rgba(255,255,255,0.2)",
            spikethickness=1,
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            title="Price (EGP)",
            tickfont=dict(size=11),
            showspikes=True,
            spikecolor="rgba(255,255,255,0.2)",
            spikethickness=1,
        ),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Summary banner
    p5v  = float(ens["p5"][-1])
    p95v = float(ens["p95"][-1])
    _conf_banner_line = ""
    if _ens_cal_ok and _conf_finite(_raw_term.get("p5")):
        _conf_banner_line = (
            f"<br><b>Conformal calibration:</b> the shaded 90% band is calibrated "
            f"(Δ90 {_conf_delta_str(_ens_cal)} from "
            f"{_ens_cal.get('n_calibration')} past folds); the faint dashed grey "
            f"lines are the <b>raw 90% band (pre-calibration)</b>. Terminal 90% "
            f"interval — raw {_raw_term['p5']:.2f} – {_raw_term['p95']:.2f} EGP → "
            f"calibrated {p5v:.2f} – {p95v:.2f} EGP. Empirical correction, "
            f"not a coverage guarantee."
        )
    elif conformal_info.get("any_applied"):
        _conf_banner_line = (
            "<br><b>Conformal calibration:</b> per-model bands are calibrated, "
            "but the ensemble band shown is raw (not enough Weighted Ensemble "
            "outer-fold records to calibrate it — see caption above)."
        )
    st.markdown(f"""
    <div class="info-banner" style="margin-top:0;">
      <b>Reading the chart:</b> The faint lines are <b>individual Monte Carlo paths</b> — each is a
      realistic possible future. They go <b>both up and down</b>. The dashed bold lines are each
      model's <b>mean path</b>. The solid pink line is the <b>Ensemble</b> (weighted average of all models).
      The shaded bands are <b>interquartile ranges</b> and the outer pink fill is the <b>90% prediction interval (P5–P95)</b>.<br>
      <b>Price range at horizon ({future_dates[-1].strftime('%d %b %Y')}):</b>
      &nbsp; P5 <span class="neg">▼ {p5v:.2f}</span>
      &nbsp;·&nbsp; Mean <span class="{ret_color}">{exp_price:.2f}</span>
      &nbsp;·&nbsp; P95 <span class="pos">▲ {p95v:.2f}</span>  EGP{_conf_banner_line}
    </div>
    """, unsafe_allow_html=True)

# ── TAB 2: MODEL COMPARISON ───────────────────
with tab2:
    mnames  = [m for m in results if m != "Ensemble"] + (["Ensemble"] if "Ensemble" in results else [])
    mprices = [float(results[m]["mean"][-1]) for m in mnames]
    mrets   = [(p - S0)/S0*100 for p in mprices]
    mvols   = [float(results[m]["sigma"])*np.sqrt(TRADING_DAYS_YEAR)*100 for m in mnames]
    mploss  = [float(results[m]["prob_loss"])*100 for m in mnames]
    mcolors = [MODEL_COLORS.get(m,"#888") for m in mnames]

    bfig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Mean simulated return (%)","Annualised volatility, simulated (%)","Paths below last close (%)"],
        horizontal_spacing=0.08
    )
    for col, vals, fmt in [(1, mrets,"{:.1f}%"), (2, mvols,"{:.1f}%"), (3, mploss,"{:.0f}%")]:
        bfig.add_trace(go.Bar(
            x=mnames, y=vals,
            marker_color=mcolors,
            marker_line_width=0,
            text=[fmt.format(v) for v in vals],
            textposition="outside",
            textfont=dict(size=11, color="#e8f4ff"),
            showlegend=False
        ), row=1, col=col)

    bfig.update_layout(
        template="plotly_dark", paper_bgcolor="#020408", plot_bgcolor="#070d16",
        height=380, margin=dict(l=16,r=16,t=48,b=16),
        font=dict(color="#94a3b8"),
    )
    bfig.update_xaxes(tickfont=dict(size=10), gridcolor="rgba(255,255,255,0.03)")
    bfig.update_yaxes(gridcolor="rgba(255,255,255,0.04)", tickfont=dict(size=10))
    st.plotly_chart(bfig, use_container_width=True)

    if conformal_info.get("any_applied"):
        _raw_txt = (f" Ensemble terminal 90% interval: raw "
                    f"{_raw_term['p5']:.2f} – {_raw_term['p95']:.2f} EGP → calibrated "
                    f"{_cal_term['p5']:.2f} – {_cal_term['p95']:.2f} EGP."
                    if _ens_cal_ok and _conf_finite(_raw_term.get("p5"))
                    and _conf_finite(_cal_term.get("p5")) else
                    " The ensemble row's P5/P95 remain raw (ensemble not calibrated).")
        st.caption(
            "🎯 P5 / P95 below are conformal-calibrated where a matching "
            "saved backtest allowed it (per-model: "
            + (", ".join(_conf_report["per_model_calibrated"]) or "none")
            + ")." + _raw_txt
            + " Empirical correction from past folds, not a coverage guarantee."
        )

    # Table
    tbl  = "<table class='model-table'><thead><tr>"
    tbl += "<th>Model</th><th>Mean EGP (simulated)</th><th>Return</th>"
    tbl += "<th>P5</th><th>P95</th><th>Below last close</th><th>Descriptive label</th>"
    tbl += "</tr></thead><tbody>"
    for m in mnames:
        r       = results[m]
        ep      = float(r["mean"][-1])
        er      = (ep - S0) / S0 * 100
        lo      = float(r["p5"][-1])
        hi      = float(r["p95"][-1])
        pl      = float(r["prob_loss"]) * 100
        sig, _  = signal_label(er, float(r["prob_loss"]), horizon_days=forecast_days)
        mc      = MODEL_COLORS.get(m, "#888")
        rc      = "var(--green)" if er >= 0 else "var(--red)"
        plc     = "var(--red)" if pl > 50 else "var(--amber)" if pl > 35 else "var(--green)"
        tbl += (
            f"<tr>"
            f"<td style='color:{mc};font-weight:700'>{m}</td>"
            f"<td>{ep:.2f}</td>"
            f"<td style='color:{rc}'>{er:+.1f}%</td>"
            f"<td style='color:var(--muted)'>{lo:.2f}</td>"
            f"<td style='color:var(--muted)'>{hi:.2f}</td>"
            f"<td style='color:{plc}'>{pl:.0f}%</td>"
            f"<td>{sig}</td>"
            f"</tr>"
        )
    tbl += "</tbody></table>"
    st.markdown(tbl, unsafe_allow_html=True)

# ── TAB 3: RISK ───────────────────────────────
with tab3:
    lr = _lr_hist
    c1, c2 = st.columns(2)

    with c1:
        v95 = float(_hist_var["p5_return"]) * 100
        v99 = _var99_pct
        hf  = go.Figure()
        hf.add_trace(go.Histogram(x=lr*100, nbinsx=60, marker_color="#00c8ff",
                                  marker_line_width=0, opacity=0.75, name="Returns"))
        hf.add_vline(x=v95, line_color="#ffb830", line_dash="dash",
                     annotation_text=f"Historical 1-day VaR 95% (5th pct return): {v95:.2f}%",
                     annotation_font_size=11, annotation_font_color="#ffb830")
        hf.add_vline(x=v99, line_color="#ff4d6d", line_dash="dash",
                     annotation_text=f"Historical 1-day VaR 99% (1st pct return): {v99:.2f}%",
                     annotation_font_size=11, annotation_font_color="#ff4d6d")
        hf.update_layout(
            template="plotly_dark", paper_bgcolor="#020408", plot_bgcolor="#070d16",
            height=360, margin=dict(l=16,r=16,t=44,b=16),
            title=dict(text="Daily log-return distribution + historical VaR", font=dict(size=13,color="#94a3b8"), x=0),
            xaxis=dict(title="Daily Return (%)", gridcolor="rgba(255,255,255,0.04)"),
            yaxis=dict(title="Frequency",        gridcolor="rgba(255,255,255,0.04)"),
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
            height=360, margin=dict(l=16,r=16,t=44,b=16),
            title=dict(text="Rolling 21-Day Volatility (Annualised)", font=dict(size=13,color="#94a3b8"), x=0),
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            yaxis=dict(title="Volatility (%)", gridcolor="rgba(255,255,255,0.04)"),
        )
        st.plotly_chart(vf, use_container_width=True)

    kurt  = float(stats.kurtosis(lr))
    skew  = float(stats.skew(lr))
    maxdd = float((prices/prices.cummax()-1).min()*100)

    risk_df = pd.DataFrame({
        "Metric":  [_var95_label,
                    f"Historical 1-day VaR 99% (1st percentile of daily log returns, {_hist_start}–{_hist_end})",
                    _cvar95_label,"Max Drawdown",
                    "Skewness","Excess Kurtosis","Trading Days"],
        "Value":   [f"{float(_hist_var['var95_loss'])*100:.3f}% loss",
                    f"{float(_hist_var['var99_loss'])*100:.3f}% loss",
                    f"{float(_hist_var['cvar95_loss'])*100:.3f}% loss",
                    f"{maxdd:.2f}%",
                    f"{skew:.3f}", f"{kurt:.3f}", f"{len(lr):,}"],
        "Meaning": ["Losses were worse than this on about 5% of days "
                    f"(5th-percentile daily log return {v95:.3f}%; "
                    f"n={int(_hist_var['n']):,} days) — not a maximum loss",
                    "Losses were worse than this on about 1% of days "
                    f"(1st-percentile daily log return {v99:.3f}%) — not a maximum loss",
                    "Average loss on the worst ~5% of days (daily)",
                    "Worst peak-to-trough",">0 = right-skewed",">0 = fat tails","History used"],
    })
    st.dataframe(risk_df, use_container_width=True, hide_index=True)

# ── TAB 4: DATA TABLE ─────────────────────────
with tab4:
    en  = results.get("Ensemble", results[list(results.keys())[-1]])
    dfr = {
        "Date":             future_dates,
        "Forecast (Mean)":  en["mean"],
        "P5":               en["p5"],
        "P95":              en["p95"],
        "Share below last close": [f"{en['prob_loss']*100:.0f}%"] * len(future_dates),
    }
    for nm in [m for m in results if m != "Ensemble"]:
        dfr[nm] = results[nm]["mean"]

    df = pd.DataFrame(dfr)
    df["Date"] = df["Date"].dt.strftime("%d %b %Y")

    freq = st.radio("Frequency", ["Daily","Weekly","Monthly"], horizontal=True)
    if freq == "Weekly":  df = df.iloc[::5].reset_index(drop=True)
    if freq == "Monthly": df = df.iloc[::21].reset_index(drop=True)

    num_cols = [c for c in df.columns if c not in ("Date","Share below last close")]
    st.dataframe(
        df.style.format({c: "{:.2f}" for c in num_cols}),
        use_container_width=True, height=560
    )
    st.download_button(
        "⬇ Download CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        f"{ticker}_forecast.csv", "text/csv"
    )

# ─────────────────────────────────────────────
# DISCLAIMER
# ─────────────────────────────────────────────
st.markdown("""
<div class="disclaimer">
  ⚠ <b>DISCLAIMER — Educational Use Only.</b>
  Forecasts are probabilistic outputs from statistical models fitted to historical price data.
  They do not constitute financial advice. EGX securities carry currency risk, political risk,
  liquidity risk, and macroeconomic shocks no model can fully anticipate.
  Conformal calibration, when applied, is an empirical correction from past backtest folds —
  not a guarantee that a nominal 90% band covers future outcomes 90% of the time.
  Consult a licensed financial advisor before investing.
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SUMMARY REPORT (human-readable — separate from the raw CSV in the Data
# Table tab). Built entirely from values already computed above in this same
# script run; nothing here is fetched or invented separately.
# ─────────────────────────────────────────────
_weights = ens.get("weights", {})
_weights_line = " | ".join(f"{m}: {w*100:.1f}%" for m, w in sorted(_weights.items(), key=lambda kv: -kv[1]))
_weight_basis = ("suitability + out-of-sample performance (alpha/beta/gamma)"
                  if weight_source == "suitability_performance" else
                  "backtest — derived from out-of-sample walk-forward RMSE"
                  if weight_source == "backtest" else
                  "equal — run a Backtest for this ticker to derive data-driven weights")

_model_rows = []
for m in [n for n in results if n != "Ensemble"]:
    r = results[m]
    ep = float(r["mean"][-1]); er = (ep - S0) / S0 * 100
    lo = float(r["p5"][-1]);   hi = float(r["p95"][-1])
    pl = float(r["prob_loss"]) * 100
    sig, _ = signal_label(er, float(r["prob_loss"]), horizon_days=forecast_days)
    _model_rows.append(f"{m:<16} {ep:>14.2f}   {er:>+7.1f}%   {lo:>8.2f}   {hi:>8.2f}   {pl:>10.0f}%   {sig}")

_shock_desc_txt = (f"{shock_configs[0]['type']} · Day {shock_configs[0]['day']} · "
                   f"{(np.exp(shock_configs[0]['magnitude'])-1)*100:+.0f}% impact") if shock_configs else None
_lr_report = _lr_hist
_v95_loss  = float(_hist_var["var95_loss"]) * 100
_v95_ret   = float(_hist_var["p5_return"]) * 100
_v99_loss  = float(_hist_var["var99_loss"]) * 100
_cvar_loss = float(_hist_var["cvar95_loss"]) * 100
_maxdd = float((prices / prices.cummax() - 1).min() * 100)
_skew = float(stats.skew(_lr_report))
_kurt = float(stats.kurtosis(_lr_report))

# Phase C txt section — same _conf_report dict the PDF receives.
def _term_str(term):
    if term and _conf_finite(term.get("p5")) and _conf_finite(term.get("p95")):
        med = (f", median {float(term['median']):.2f}"
               if _conf_finite(term.get("median")) else "")
        return f"{float(term['p5']):.2f} - {float(term['p95']):.2f} EGP{med}"
    return "n/a"

_deltas = _conf_report.get("interval_deltas") or {}
_conf_txt = "\n".join([
    f"Status:          {_conf_report['status']}"
    + (f" ({_conf_report['reason']})"
       if _conf_report["status"] == "UNAVAILABLE" and _conf_report.get("reason")
       else ""),
    f"Ensemble method: {_conf_report.get('ensemble_method') or 'n/a (single model)'}",
    f"Ensemble calibrated: {'yes' if _conf_report['ensemble_calibrated'] else 'no'}"
    + (f" — {_conf_report['ensemble_source']}"
       if _conf_report.get("ensemble_source") else ""),
    "Per-model calibrated: "
    + (", ".join(_conf_report["per_model_calibrated"]) or "none"),
    f"Calibration folds (ensemble): {_conf_report.get('n_calibration')}"
    + (f" ({_conf_report.get('date_start')} to {_conf_report.get('date_end')})"
       if _conf_report.get("date_start") else ""),
    f"Method:          {_conf_report.get('method') or 'n/a'}"
    + (" (interval-delta conformal, the default; per-quantile shifts are "
       "an option in code, not the default)"
       if _conf_report.get("method") == "interval" else "")
    + (f", recency half-life {_conf_report.get('half_life_folds')} folds"
       if _conf_report.get("half_life_folds") is not None else ""),
    "Interval deltas (log-space, + = widen / - = shrink): "
    + (", ".join(f"{lvl}: {float(_deltas[lvl]):+.3f}"
                 for lvl in ("0.50", "0.80", "0.90")
                 if _conf_finite(_deltas.get(lvl))) or "n/a"),
    f"Raw terminal 90% interval:        {_term_str(_conf_report['raw_terminal_interval'])}",
    f"Calibrated terminal 90% interval: {_term_str(_conf_report['calibrated_terminal_interval'])}",
    "Note: empirical correction from past backtest folds, not a coverage",
    "guarantee (exchangeability fails under regime change; small n).",
])

report_text = f"""EGX30 STOCHASTIC FORECASTER — FORECAST SUMMARY REPORT
{'=' * 60}
Ticker:          {ticker} — {EGX30.get(ticker, ticker)}
Generated:       {generated_at.strftime('%d %b %Y, %H:%M:%S')} Cairo
Last Close:      {S0:.2f} EGP ({prices.index[-1].strftime('%d %b %Y')})
Regime:          {regime.upper()}
Ensemble Basis:  {_weight_basis}
Random Seed:     {st.session_state.get("seed_used", int(seed))}
Monte Carlo Paths: {st.session_state.get("active_n_paths_used", n_paths):,}
Models:          {", ".join(selected_models)}
Sentiment:       {user_sentiment:+.1f}   Inflation: {annual_inflation:.0f}%/yr   Risk-Free: {risk_free_annual:.1f}%/yr
Macro note:      inflation/risk-free defaults are a default value, undated — edit to current CBE/CAPMAS figures
{("Shock:           " + _shock_desc_txt) if shock_configs else "Shock:           none"}
{("WARNING: model roles provisional (suitability only, no backtest performance)" if roles_provisional and suitability_scores else "")}

FORECAST — {forecast_days} TRADING DAYS AHEAD
{'-' * 60}
Ensemble mean (simulated):      {exp_price:.2f} EGP
Nominal Return:                 {exp_ret:+.1f}%
Real Return (inflation-adj.):   {real_ret:+.1f}%
Share of paths below last close: {prob_loss*100:.0f}%
Share of paths above last close: {prob_gain*100:.0f}%
Annualised Volatility:          {vol_ann:.1f}%
Model-Implied Sharpe:           {sharpe:.2f}   (model-implied, not backtested)
Descriptive label:              {signal}
{signal_thresholds_text(forecast_days)}

PER-MODEL COMPARISON
{'-' * 60}
{'Model':<16} {'Mean EGP (sim)':>14}   {'Return':>8}   {'P5':>8}   {'P95':>8}   {'Below close':>11}   Descriptive label
""" + "\n".join(_model_rows) + f"""

ENSEMBLE WEIGHTS
{'-' * 60}
{_weights_line}
(source: {_weight_basis})

CONFORMAL CALIBRATION (PHASE C)
{'-' * 60}
{_conf_txt}

RISK METRICS (HISTORICAL, {len(_lr_report):,} TRADING DAYS)
{'-' * 60}
{_var95_label}: {_v95_loss:.3f}% loss
  (5th-percentile daily log return {_v95_ret:.3f}%; losses were worse than
  this on about 5% of days — not a maximum loss)
Historical 1-day VaR 99% (1st percentile of daily log returns, {_hist_start}–{_hist_end}): {_v99_loss:.3f}% loss
  (losses were worse than this on about 1% of days)
{_cvar95_label}: {_cvar_loss:.3f}% loss
Max Drawdown:         {_maxdd:.2f}%
Skewness:             {_skew:.3f}
Excess Kurtosis:      {_kurt:.3f}

DISCLAIMER
{'-' * 60}
Educational use only. Forecasts are probabilistic outputs from statistical
models fitted to historical price data. They do not constitute financial
advice. EGX securities carry currency risk, political risk, liquidity risk,
and macroeconomic shocks no model can fully anticipate. Conformal
calibration is an empirical correction from past folds, not a coverage
guarantee. Consult a licensed financial advisor before investing.
"""

st.download_button(
    "⬇ Download Summary Report (.txt)",
    report_text.encode("utf-8"),
    f"{ticker}_forecast_report_{generated_at.strftime('%Y%m%d_%H%M')}.txt",
    "text/plain",
    use_container_width=True,
)

# PDF export — same underlying numbers as the .txt report above, just
# formatted as a single shareable document instead of plain text.
_pdf_model_rows = []
for m in [n for n in results if n != "Ensemble"] + (["Ensemble"] if "Ensemble" in results else []):
    r = results[m]
    ep = float(r["mean"][-1]); er = (ep - S0) / S0 * 100
    lo = float(r["p5"][-1]);   hi = float(r["p95"][-1])
    pl = float(r["prob_loss"]) * 100
    sig, _ = signal_label(er, float(r["prob_loss"]), horizon_days=forecast_days)
    _pdf_model_rows.append(dict(model=m, target=ep, ret_pct=er, p5=lo, p95=hi, loss_prob_pct=pl, signal=sig))

_pdf_risk_rows = [
    (_var95_label, f"{_v95_loss:.3f}% loss",
     "Losses were worse than this on about 5% of days "
     f"(5th-percentile daily log return {_v95_ret:.3f}%; "
     f"n={int(_hist_var['n']):,} days) — not a maximum loss"),
    (f"Historical 1-day VaR 99% (1st percentile of daily log returns, {_hist_start}–{_hist_end})",
     f"{_v99_loss:.3f}% loss",
     "Losses were worse than this on about 1% of days — not a maximum loss"),
    (_cvar95_label, f"{_cvar_loss:.3f}% loss",
     "Average loss on the worst ~5% of days (daily)"),
    ("Max Drawdown",      f"{_maxdd:.2f}%","Worst peak-to-trough"),
    ("Skewness",          f"{_skew:.3f}",  ">0 = right-skewed"),
    ("Excess Kurtosis",   f"{_kurt:.3f}",  ">0 = fat tails"),
    ("Trading Days",      f"{len(_lr_report):,}", "History used"),
]
_shock_desc = None
if shock_configs:
    _c = shock_configs[0]
    _shock_desc = f"{_c['type']} · Day {_c['day']} · {(np.exp(_c['magnitude'])-1)*100:+.0f}% impact"

# New optional report sections (implementation_plan_v5_final.md, Locked Decision 12)
# — all None/empty when the suitability+performance toggle wasn't used, so the
# PDF gracefully falls back to its previous shape (see report.py backward-compat test).
_pdf_suitability_rows = None
_pdf_weight_config = None
_pdf_stress_episodes = None
if suitability_scores:
    _role_reasons = {
        "PRIMARY": ("Provisional (suitability only — no backtest performance available)."
                    if roles_provisional else
                    "High historical relevance and out-of-sample performance for this stock."),
        "SUPPORTING": "Moderate historical relevance; contributes as a secondary model.",
        "BASELINE": "Structurally a reference/baseline model for stress purposes.",
        "LOW RELEVANCE": "Limited historical evidence of fit for this stock.",
        "EXCLUDED": "Calibration failed or model not applicable for this stock.",
    }
    _pdf_suitability_rows = []
    for m, score in suitability_scores.items():
        role = model_roles.get(m) if model_roles else None
        role_str = role.value if hasattr(role, "value") else str(role or "—")
        _pdf_suitability_rows.append(dict(
            model=m, suitability=score, role=role_str,
            reason=_role_reasons.get(role_str, ""),
        ))
    if weight_source == "suitability_performance":
        _pdf_weight_config = dict(alpha=alpha_override, beta=beta_override, gamma=gamma_override)
    if stress_episodes_detected:
        _pdf_stress_episodes = [
            dict(start_date=e.start_date, end_date=e.end_date, duration=e.duration,
                 maximum_drawdown=e.maximum_drawdown, maximum_rolling_volatility=e.maximum_rolling_volatility,
                 detection_reason=e.detection_reason)
            for e in stress_episodes_detected
        ]

# Attach each model's final ensemble weight (if computed) so the PDF's Model
# Comparison table can show a Weight column — report.py only adds it when
# present, so this is a no-op when weights weren't computed this run.
_ensemble_weights = ens.get("weights") if isinstance(ens.get("weights"), dict) else None
if _ensemble_weights:
    for row in _pdf_model_rows:
        if row["model"] in _ensemble_weights:
            row["weight"] = _ensemble_weights[row["model"]]

# Phase B: backtest evidence for the PDF, only when the saved backtest is
# for THIS ticker (never attach another ticker's evidence to a report).
_pdf_backtest_rows = None
_pdf_backtest_meta = None
_bt_saved = st.session_state.get("backtest_weights")
if _bt_saved and _bt_saved.get("ticker") == ticker and _bt_saved.get("metrics"):
    _pdf_backtest_rows = [
        dict(model=m,
             n_folds=(v or {}).get("n_folds_used"),
             log_rmse=(v or {}).get("log_rmse"),
             coverage90=(v or {}).get("coverage90"),
             crps=(v or {}).get("crps"),
             dm_p_vs_naive=(v or {}).get("dm_p_vs_naive"))
        for m, v in _bt_saved["metrics"].items()
    ]
    _pdf_backtest_meta = dict(
        computed_at=_bt_saved.get("computed_at"),
        n_folds=_bt_saved.get("n_folds"),
        test_horizon=_bt_saved.get("test_horizon"),
        seed=_bt_saved.get("seed"),
    )

try:
    _pdf_bytes = build_forecast_pdf(
        ticker=ticker, ticker_name=EGX30.get(ticker, ticker),
        regime=regime, weight_source=weight_source,
        s0=S0, last_price_date=prices.index[-1].strftime("%d %b %Y"),
        forecast_days=forecast_days, generated_at=generated_at,
        exp_price=exp_price, exp_ret=exp_ret, real_ret=real_ret,
        prob_gain=prob_gain, prob_loss=prob_loss,
        sharpe=sharpe, vol_ann=vol_ann, signal=signal,
        model_rows=_pdf_model_rows, risk_rows=_pdf_risk_rows, shock_desc=_shock_desc,
        run_config=dict(seed=st.session_state.get("seed_used", int(seed)),
                        n_paths=st.session_state.get("active_n_paths_used", n_paths),
                        models=", ".join(selected_models),
                        sentiment=f"{user_sentiment:+.1f}",
                        inflation_pct=annual_inflation, risk_free_pct=risk_free_annual,
                        roles_provisional=bool(roles_provisional and suitability_scores),
                        # Phase B: exact data window behind this forecast
                        # (prices is the series actually simulated from).
                        data_start=prices.index[0].strftime("%d %b %Y"),
                        data_end=prices.index[-1].strftime("%d %b %Y"),
                        n_obs=len(prices),
                        data_window=(f"{prices.index[0].strftime('%d %b %Y')} to "
                                     f"{prices.index[-1].strftime('%d %b %Y')} "
                                     f"({len(prices):,} observations)"),
                        # Phase C: calibration status/deltas/raw vs
                        # calibrated terminal interval + ensemble method.
                        conformal=_conf_report),
        suitability_rows=_pdf_suitability_rows, weight_config=_pdf_weight_config,
        stress_episodes=_pdf_stress_episodes,
        backtest_rows=_pdf_backtest_rows, backtest_meta=_pdf_backtest_meta,
    )
    st.download_button(
        "📄 Download PDF Report",
        _pdf_bytes,
        f"{ticker}_forecast_report_{generated_at.strftime('%Y%m%d_%H%M')}.pdf",
        "application/pdf",
        use_container_width=True,
    )
except Exception as e:
    st.warning(f"PDF report could not be generated ({e}). The .txt report above is still available.")
