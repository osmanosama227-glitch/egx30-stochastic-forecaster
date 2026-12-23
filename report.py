"""
report.py — PDF report generation for the EGX30 Stochastic Forecaster.

Builds a single-document PDF summarizing one forecast run: ticker, regime,
ensemble mean (simulated) and range, per-model comparison, and historical
risk metrics. Descriptive labels only — statistical / stochastic models,
not financial advice.
Every number in the report is passed in from the page's already-computed
results — this module only formats, it never recomputes or refetches
anything, so the PDF can't drift from what the page actually showed.
"""

import io
import math
import re
from xml.sax.saxutils import escape as _xml_escape

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_LEFT

from metrics import cairo_now, signal_thresholds_text

ACCENT   = colors.HexColor("#0e6ba8")
GREEN    = colors.HexColor("#0a8a63")
RED      = colors.HexColor("#c23050")
MUTED    = colors.HexColor("#5a7a99")
DARKTXT  = colors.HexColor("#111827")
ROWALT   = colors.HexColor("#f4f7fa")


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("ReportTitle", parent=ss["Heading1"], fontSize=18,
                           textColor=ACCENT, spaceAfter=2))
    ss.add(ParagraphStyle("ReportSub", parent=ss["Normal"], fontSize=9,
                           textColor=MUTED, spaceAfter=10))
    ss.add(ParagraphStyle("SectionHead", parent=ss["Heading2"], fontSize=12,
                           textColor=DARKTXT, spaceBefore=14, spaceAfter=6))
    ss.add(ParagraphStyle("Body", parent=ss["Normal"], fontSize=9,
                           textColor=DARKTXT, leading=13))
    ss.add(ParagraphStyle("Disclaimer", parent=ss["Normal"], fontSize=7.5,
                           textColor=MUTED, leading=11, alignment=TA_LEFT))
    ss.add(ParagraphStyle("Cell", parent=ss["Normal"], fontSize=8,
                           textColor=DARKTXT, leading=10))
    return ss


def _esc(text):
    """XML-escape free text before it enters a Paragraph (reportlab parses
    Paragraph markup, so a raw '&' or '<' in a ticker name / shock
    description / risk row would crash or corrupt the PDF)."""
    return _xml_escape("" if text is None else str(text))


def _wrap(text, style):
    """Wraps free-text table content in a Paragraph so reportlab actually
    wraps it within the column width instead of letting it silently
    overflow into the next column (plain strings in Table cells don't wrap).
    Content is XML-escaped: callers pass plain text, never markup."""
    return Paragraph(_esc(text), style)


def _finite(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _fmt(v, spec=".2f", suffix=""):
    """Format a number, 'n/a' for None/NaN/inf — never print 'nan'."""
    return f"{float(v):{spec}}{suffix}" if _finite(v) else "n/a"


def _fmt_signed(v, spec="+.1f", suffix="%"):
    return f"{float(v):{spec}}{suffix}" if _finite(v) else "n/a"


def _fmt_frac_pct(v, spec=".0f"):
    """Format a coverage/directional value: 0-1 fraction -> %, values
    already in percent (>1.5) are shown as-is."""
    if not _finite(v):
        return "n/a"
    v = float(v)
    return f"{v * 100:{spec}}%" if v <= 1.5 else f"{v:{spec}}%"


def _fmt_p(v):
    if not _finite(v):
        return "n/a"
    return "<0.001" if float(v) < 0.001 else f"{float(v):.3f}"


def _fmt_interval(term):
    """Terminal interval dict {p5, median, p95} -> 'p5 - p95 EGP (median m)',
    'n/a' for missing/NaN bounds — never print 'nan'."""
    if not isinstance(term, dict):
        return "n/a"
    p5, p95, med = term.get("p5"), term.get("p95"), term.get("median")
    if not (_finite(p5) and _finite(p95)):
        return "n/a"
    out = f"{float(p5):.2f} - {float(p95):.2f} EGP"
    if _finite(med):
        out += f" (median {float(med):.2f})"
    return out


def _plain(text):
    """Strips emoji/symbols that Helvetica can't render (they show as black
    boxes in the PDF) while keeping the plain-text label."""
    return re.sub(r"[^\x00-\x7F]+", "", text).strip()


def _kv_table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARKTXT),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, ROWALT]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dde3ea")),
    ]))
    return t


def _header_table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 1), (-1, -1), DARKTXT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROWALT]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dde3ea")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
    ]))
    return t


def build_forecast_pdf(
    *, ticker, ticker_name, regime, weight_source,
    s0, last_price_date, forecast_days, generated_at=None,
    exp_price, exp_ret, real_ret, prob_gain, prob_loss,
    sharpe, vol_ann, signal,
    model_rows, risk_rows, shock_desc=None,
    suitability_rows=None, weight_config=None,
    stress_parameters=None, stress_episodes=None, run_config=None,
    backtest_rows=None, backtest_meta=None,
) -> bytes:
    """
    model_rows: list of dicts with keys
        model, target (the model's simulated mean price; displayed as
        "Mean EGP (simulated)"), ret_pct, p5, p95, loss_prob_pct
        (share of paths below last close, %), signal (descriptive label)
        optionally: weight (0-1 float) — this model's final contribution to
        the ensemble output; adds a "Weight" column when present on ANY row.
    risk_rows: list of (metric, value, meaning) tuples — same content as
        the Risk tab's table.

    New (implementation_plan_v5_final.md, Locked Decision 12) — all optional,
    each section is only rendered when its data is supplied, so existing
    callers that don't pass them get an unchanged PDF:

    suitability_rows: list of dicts {model, suitability, role, reason} —
        renders the Model Suitability & Roles table.
    weight_config: dict {alpha, beta, gamma} — when weight_source is
        "suitability_performance", this renders the exact alpha/beta/gamma
        used, so the report is reproducible from its own numbers.
    stress_parameters: dict {param_name: {"value": float, "source_type": str,
        "note": str}} — e.g. from stress_engine.StockStressEngine's output
        (StressParameter.__dict__ per key). Renders the Stress Scenario
        Assumptions table with an explicit Source column
        (HISTORICAL_ESTIMATE / QUANTILE_ESTIMATE / SCENARIO_ASSUMPTION /
        DOCUMENTED_MULTIPLIER) so a reader never has to guess where a number
        came from.
    stress_episodes: list of dicts {start_date, end_date, duration,
        maximum_drawdown, maximum_rolling_volatility, detection_reason} —
        e.g. from diagnostics.StressEpisode.__dict__. Renders the Detected
        Historical Stress Episodes table for this stock.
    backtest_rows: list of dicts {model, n_folds (or folds/n_folds_used),
        log_rmse, coverage90 (0-1 fraction or %), crps, dm_p_vs_naive
        (or dm_p)} — Phase B walk-forward evidence. Renders the Backtest
        Evidence table. NaN/missing values display as "n/a".
    backtest_meta: dict {computed_at (or date), test_horizon (or horizon),
        n_folds (or folds), seed} — provenance line for that table; every
        key optional.
    run_config may also carry data_window (str) or data_start/data_end/
        n_obs (or start/end) — displayed as the Data window row.
    run_config may also carry conformal (dict, Phase C) with keys
        enabled, status, reason, ensemble_source, ensemble_method,
        ensemble_calibrated, per_model_calibrated (list), n_calibration,
        date_start, date_end, method, half_life_folds, interval_deltas
        ({"0.50":..,"0.80":..,"0.90":..} log-space), raw_terminal_interval
        and calibrated_terminal_interval ({p5, median, p95}). Renders the
        Conformal Calibration section; every key optional, NaN/missing
        values display as "n/a", free text is escaped.

    Weight display policy: model_rows weights are shown exactly as
    supplied (never silently renormalised). If any supplied weight is
    non-finite, or the finite weights sum to something deviating from 1
    by more than 0.02, a footnote under the Model Comparison table says
    so — the reader sees the discrepancy instead of a tidied number.

    Returns the PDF as raw bytes, ready for st.download_button.
    """
    # Default to Cairo time; a naive passed-in datetime is treated as
    # Cairo local time (labelled as such below) rather than crashing or
    # silently implying UTC.
    generated_at = generated_at or cairo_now()
    ss = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
    )
    story = []

    weight_source_label = {
        "suitability_performance": "data-driven (suitability + out-of-sample performance)",
        "backtest": "backtest-derived (inverse-MSE, shrunk/capped)",
        "equal": "equal (no backtest run yet)",
    }.get(weight_source, weight_source)
    regime_label = str(regime).upper() if regime else "UNKNOWN"

    story.append(Paragraph("EGX30 Stochastic Forecaster — Forecast Report", ss["ReportTitle"]))
    story.append(Paragraph(
        f"{_esc(ticker_name)} ({_esc(ticker)}) &nbsp;·&nbsp; Generated {generated_at.strftime('%d %b %Y, %H:%M')} Cairo "
        f"&nbsp;·&nbsp; Regime: {_esc(regime_label)} &nbsp;·&nbsp; "
        f"Ensemble weights: {_esc(weight_source_label)}",
        ss["ReportSub"]
    ))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#dde3ea"), thickness=0.8))

    story.append(Paragraph("Summary", ss["SectionHead"]))
    summary_rows = [
        ["Current price", f"{_fmt(s0)} EGP  (as of {last_price_date})"],
        ["Forecast horizon", f"{forecast_days} trading days"],
        ["Ensemble mean (simulated)", f"{_fmt(exp_price)} EGP  ({_fmt_signed(exp_ret)} nominal, {_fmt_signed(real_ret)} real)"],
        ["Share of paths ending above / below last close", f"{_fmt_frac_pct(prob_gain)} / {_fmt_frac_pct(prob_loss)}"],
        ["Descriptive label", _plain(signal or "")],
        ["Descriptive label thresholds", _wrap(signal_thresholds_text(forecast_days), ss["Cell"])],
        ["Model-implied Sharpe (not backtested)", _fmt(sharpe)],
        ["Annualised volatility (realized in simulation)", _fmt(vol_ann, ".1f", "%")],
    ]
    if weight_config and weight_source == "suitability_performance":
        # .get with n/a fallback: a partial weight_config must not crash.
        summary_rows.append([
            "Ensemble weighting formula",
            _wrap(
                f"alpha={_fmt(weight_config.get('alpha'))}, beta={_fmt(weight_config.get('beta'))} "
                f"(Score = alpha*Performance + beta*Suitability), "
                f"gamma={_fmt(weight_config.get('gamma'))} (shrinkage toward equal weight)",
                ss["Cell"],
            ),
        ])
    if shock_desc:
        summary_rows.append(["Shock scenario active", _wrap(shock_desc, ss["Cell"])])
    if run_config:
        # Phase A: seed/paths/inputs so the report is reproducible.
        summary_rows.append(["Random seed", str(run_config.get("seed"))])
        summary_rows.append(["Monte Carlo paths", f"{int(run_config.get('n_paths', 0)):,}"
                             if run_config.get("n_paths") else "—"])
        if run_config.get("models"):
            summary_rows.append(["Models", _wrap(run_config["models"], ss["Cell"])])
        # Phase B: the exact data window behind the forecast.
        _data_window = run_config.get("data_window")
        if not _data_window:
            _d_start = run_config.get("data_start") or run_config.get("start")
            _d_end = run_config.get("data_end") or run_config.get("end")
            _n_obs = run_config.get("n_obs")
            if _d_start or _d_end or _n_obs:
                _data_window = " to ".join(str(x) for x in (_d_start, _d_end) if x)
                if _n_obs:
                    _data_window += f" ({int(_n_obs):,} observations)" \
                        if _finite(_n_obs) else f" ({_n_obs} observations)"
        if _data_window:
            summary_rows.append(["Data window", _wrap(_data_window, ss["Cell"])])
        summary_rows.append(["Inputs", _wrap(
            f"sentiment {run_config.get('sentiment')}, "
            f"inflation {run_config.get('inflation_pct')}%/yr, "
            f"risk-free {run_config.get('risk_free_pct')}%/yr "
            f"(macro defaults are a default value, undated — edit to "
            f"current CBE/CAPMAS figures)", ss["Cell"])])
        if run_config.get("roles_provisional"):
            summary_rows.append(["Model roles",
                                 "PROVISIONAL — suitability only (no backtest performance)"])
    story.append(_kv_table(summary_rows, col_widths=[75 * mm, 95 * mm]))

    story.append(Paragraph("Model Comparison", ss["SectionHead"]))
    has_weight = any("weight" in r and r["weight"] is not None for r in model_rows)
    # Weight validation (footnote policy, see docstring): never renormalise
    # silently; flag non-finite weights or a sum deviating from 1 by >0.02.
    _weight_footnote = None
    if has_weight:
        _supplied = [r.get("weight") for r in model_rows if r.get("weight") is not None]
        _finite_w = [float(w) for w in _supplied if _finite(w)]
        if len(_finite_w) != len(_supplied):
            _weight_footnote = ("Note: at least one supplied ensemble weight was "
                                "missing/non-finite and is shown as n/a; weights are "
                                "displayed as supplied, not renormalised.")
        elif abs(sum(_finite_w) - 1.0) > 0.02:
            _weight_footnote = (f"Note: supplied ensemble weights sum to "
                                f"{sum(_finite_w) * 100:.1f}%, not 100% — displayed as "
                                f"supplied, not renormalised. Check the weighting source.")
    if has_weight:
        mc_header = [["Model", "Weight", "Mean EGP (simulated)", "Return", "P5", "P95", "Below last close", "Descriptive label"]]
        mc_body = [[
            _wrap(r.get("model", ""), ss["Cell"]),
            _fmt_frac_pct(r.get("weight"), ".1f") if r.get("weight") is not None else "—",
            _fmt(r.get("target")), _fmt_signed(r.get("ret_pct")),
            _fmt(r.get("p5")), _fmt(r.get("p95")),
            _fmt(r.get("loss_prob_pct"), ".0f", "%"), _plain(r.get("signal") or ""),
        ] for r in model_rows]
        col_widths = [24*mm, 16*mm, 20*mm, 16*mm, 18*mm, 18*mm, 18*mm, 26*mm]
    else:
        mc_header = [["Model", "Mean EGP (simulated)", "Return", "P5", "P95", "Below last close", "Descriptive label"]]
        mc_body = [[
            _wrap(r.get("model", ""), ss["Cell"]),
            _fmt(r.get("target")), _fmt_signed(r.get("ret_pct")),
            _fmt(r.get("p5")), _fmt(r.get("p95")),
            _fmt(r.get("loss_prob_pct"), ".0f", "%"), _plain(r.get("signal") or ""),
        ] for r in model_rows]
        col_widths = [28*mm, 24*mm, 20*mm, 22*mm, 22*mm, 22*mm, 32*mm]
    story.append(_header_table(mc_header + mc_body, col_widths=col_widths))
    if _weight_footnote:
        story.append(Spacer(1, 3))
        story.append(Paragraph(_esc(_weight_footnote), ss["Disclaimer"]))

    if backtest_rows:
        story.append(Paragraph("Backtest Evidence (walk-forward, out-of-sample)", ss["SectionHead"]))
        if backtest_meta:
            _meta_bits = []
            _bt_date = backtest_meta.get("computed_at") or backtest_meta.get("date")
            if _bt_date is not None:
                _meta_bits.append("computed " + (
                    _bt_date.strftime("%d %b %Y, %H:%M Cairo")
                    if hasattr(_bt_date, "strftime") else str(_bt_date)))
            _bt_folds = backtest_meta.get("n_folds", backtest_meta.get("folds"))
            if _bt_folds is not None:
                _meta_bits.append(f"{_bt_folds} folds")
            _bt_horizon = backtest_meta.get("test_horizon", backtest_meta.get("horizon"))
            if _bt_horizon is not None:
                _meta_bits.append(f"{_bt_horizon}-day horizon per fold")
            if backtest_meta.get("seed") is not None:
                _meta_bits.append(f"seed {backtest_meta['seed']}")
            if _meta_bits:
                story.append(Paragraph(_esc(" · ".join(_meta_bits)), ss["Body"]))
                story.append(Spacer(1, 4))
        bt_header = [["Model", "Folds", "log-RMSE", "Coverage90", "CRPS", "DM p vs Naive"]]
        bt_body = []
        for r in backtest_rows:
            _folds = r.get("n_folds", r.get("folds", r.get("n_folds_used")))
            _dm = r.get("dm_p_vs_naive", r.get("dm_p"))
            bt_body.append([
                _wrap(r.get("model", r.get("name", "")), ss["Cell"]),
                str(int(_folds)) if _finite(_folds) else "n/a",
                _fmt(r.get("log_rmse"), ".4f"),
                _fmt_frac_pct(r.get("coverage90")),
                _fmt(r.get("crps"), ".4f"),
                _fmt_p(_dm),
            ])
        story.append(_header_table(bt_header + bt_body,
                                   col_widths=[34*mm, 18*mm, 26*mm, 28*mm, 26*mm, 38*mm]))
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "Coverage90 is the share of backtest folds where the actual terminal price "
            "fell inside the raw nominal 90% (P5-P95) interval, before any conformal "
            "correction (see the Conformal Calibration section when present), so it "
            "need not equal 90%. DM p is a "
            "Diebold-Mariano test against the Naive persistence baseline "
            "(p &lt; 0.05 = evidence of skill beyond doing nothing). "
            "Backtest evidence at one horizon does not guarantee accuracy at another.",
            ss["Disclaimer"],
        ))

    _conformal = (run_config or {}).get("conformal") \
        if isinstance(run_config, dict) else None
    if isinstance(_conformal, dict) and _conformal:
        story.append(Paragraph("Conformal Calibration (Phase C)", ss["SectionHead"]))
        _deltas = _conformal.get("interval_deltas") or {}
        _delta_bits = [
            f"{lvl}: {float(_deltas[lvl]):+.3f}"
            for lvl in ("0.50", "0.80", "0.90") if _finite(_deltas.get(lvl))
        ]
        _method = _conformal.get("method")
        _method_str = str(_method) if _method else "n/a"
        if _method == "interval":
            _method_str += (" (interval-delta conformal, the default; "
                            "per-quantile shifts are an option in code, "
                            "not the default)")
        elif _method == "quantile":
            _method_str += " (per-quantile shifts)"
        if _conformal.get("half_life_folds") is not None:
            _method_str += (f", recency half-life "
                            f"{_fmt(_conformal.get('half_life_folds'), '.0f')} folds")
        _n_cal = _conformal.get("n_calibration")
        _n_str = str(int(_n_cal)) if _finite(_n_cal) else "n/a"
        if _conformal.get("date_start") or _conformal.get("date_end"):
            _n_str += (f" ({_conformal.get('date_start')} to "
                       f"{_conformal.get('date_end')})")
        _per_model = _conformal.get("per_model_calibrated") or []
        _status_str = str(_conformal.get("status") or "n/a")
        if _conformal.get("status") == "UNAVAILABLE" and _conformal.get("reason"):
            _status_str += f" ({_conformal['reason']})"
        _ens_cal_str = "yes" if _conformal.get("ensemble_calibrated") else "no"
        if _conformal.get("ensemble_source"):
            _ens_cal_str += f" - {_conformal['ensemble_source']}"
        conf_rows = [
            ["Status", _wrap(_status_str, ss["Cell"])],
            ["Ensemble method",
             _wrap(_conformal.get("ensemble_method") or "n/a (single model)",
                   ss["Cell"])],
            ["Ensemble calibrated", _wrap(_ens_cal_str, ss["Cell"])],
            ["Per-model calibrated",
             _wrap(", ".join(str(m) for m in _per_model) or "none", ss["Cell"])],
            ["Calibration folds (ensemble)", _wrap(_n_str, ss["Cell"])],
            ["Method", _wrap(_method_str, ss["Cell"])],
            ["Interval deltas (log-space)",
             _wrap((", ".join(_delta_bits)
                    + "  (+ = widen, - = shrink)") if _delta_bits else "n/a",
                   ss["Cell"])],
            ["Raw terminal 90% interval",
             _fmt_interval(_conformal.get("raw_terminal_interval"))],
            ["Calibrated terminal 90% interval",
             _fmt_interval(_conformal.get("calibrated_terminal_interval"))],
        ]
        story.append(_kv_table(conf_rows, col_widths=[75 * mm, 95 * mm]))
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "Conformal calibration measures how often past backtest intervals "
            "actually contained the outcome and widens or shrinks the bands by "
            "that amount (recency-weighted). It is an empirical correction, not "
            "a coverage guarantee: the textbook guarantee needs exchangeability, "
            "which markets violate under regime change, and the calibration fold "
            "count is small. Terminal-horizon deltas are scaled by sqrt(t/H) for "
            "earlier days (approximation); ensemble outer-fold records are "
            "Vincentized quantile averages while the live ensemble pools paths, "
            "so ensemble deltas transfer only approximately.",
            ss["Disclaimer"],
        ))

    if suitability_rows:
        story.append(Paragraph("Model Suitability & Roles", ss["SectionHead"]))
        story.append(Paragraph(
            "Suitability is derived strictly from this stock's own historical price behavior "
            "and does not change with the stress scenario selected below. GBM and ARIMA are "
            "always classified BASELINE for stress purposes — they don't structurally model "
            "volatility clustering, stochastic volatility, or jumps — not because they were "
            "excluded from consideration.",
            ss["Body"]
        ))
        story.append(Spacer(1, 4))
        suit_header = [["Model", "Suitability", "Role", "Reason"]]
        suit_body = [[
            _wrap(r.get("model", ""), ss["Cell"]),
            f"{_fmt(r.get('suitability'), '.0f')}/100" if _finite(r.get("suitability")) else "n/a",
            _wrap(r.get("role", ""), ss["Cell"]), _wrap(r.get("reason", ""), ss["Cell"]),
        ] for r in suitability_rows]
        story.append(_header_table(suit_header + suit_body, col_widths=[26*mm, 24*mm, 28*mm, 92*mm]))

    if stress_parameters:
        story.append(Paragraph("Stress Scenario Assumptions", ss["SectionHead"]))
        story.append(Paragraph(
            "Every parameter below is explicitly sourced: HISTORICAL_ESTIMATE (derived from "
            "this stock's own detected stress episodes), QUANTILE_ESTIMATE (a percentile off "
            "its own return distribution), SCENARIO_ASSUMPTION (a user-chosen severity), or "
            "DOCUMENTED_MULTIPLIER (a justified fixed scalar used only when no stock-specific "
            "history was available).",
            ss["Body"]
        ))
        story.append(Spacer(1, 4))
        sp_header = [["Parameter", "Value", "Source", "Note"]]
        sp_body = []
        for name, p in stress_parameters.items():
            value = p.get("value") if isinstance(p, dict) else getattr(p, "value", p)
            source = p.get("source_type") if isinstance(p, dict) else getattr(p, "source_type", "")
            note = p.get("note", "") if isinstance(p, dict) else getattr(p, "note", "")
            source_str = source.value if hasattr(source, "value") else str(source)
            try:
                value_str = f"{float(value):.4f}"
            except (TypeError, ValueError):
                value_str = str(value)
            sp_body.append([_wrap(name, ss["Cell"]), value_str, _wrap(source_str, ss["Cell"]), _wrap(note, ss["Cell"])])
        story.append(_header_table(sp_header + sp_body, col_widths=[26*mm, 18*mm, 44*mm, 82*mm]))

    if stress_episodes:
        story.append(Paragraph("Detected Historical Stress Episodes", ss["SectionHead"]))
        story.append(Paragraph(
            "Periods where this stock's own price history showed a confirmed stress regime "
            "(a primary signal — severe drawdown or elevated volatility — sustained or "
            "confirmed by a second signal, not a single isolated bad day).",
            ss["Body"]
        ))
        story.append(Spacer(1, 4))
        ep_header = [["Start", "End", "Days", "Max Drawdown", "Peak Vol (ann.)", "Reason"]]
        ep_body = []
        for e in stress_episodes:
            g = (lambda k: e.get(k) if isinstance(e, dict) else getattr(e, k, None))
            dd = g("maximum_drawdown") or 0.0
            vol = g("maximum_rolling_volatility") or 0.0
            ep_body.append([
                str(g("start_date")), str(g("end_date")), str(g("duration")),
                f"{dd:.1%}", f"{vol:.1%}", _wrap(g("detection_reason") or "", ss["Cell"]),
            ])
        story.append(_header_table(ep_header + ep_body, col_widths=[22*mm, 22*mm, 14*mm, 24*mm, 24*mm, 64*mm]))

    story.append(Paragraph("Historical Risk Metrics", ss["SectionHead"]))
    risk_header = [["Metric", "Value", "Meaning"]]
    risk_body = [[_wrap(m, ss["Cell"]), _wrap(v, ss["Cell"]), _wrap(meaning, ss["Cell"])]
                 for m, v, meaning in risk_rows]
    story.append(_header_table(risk_header + risk_body, col_widths=[45*mm, 30*mm, 95*mm]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "Historical 1-day VaR 95% (5th percentile of daily log returns, "
        "window shown in its label): "
        "losses were worse than this on about 5% of days, "
        "so it is not a maximum loss. "
        "Historical 1-day CVaR 95% (daily) is the average loss on the worst "
        "~5% of days. Values are shown as positive loss magnitudes.",
        ss["Disclaimer"],
    ))

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#dde3ea"), thickness=0.8))
    story.append(Paragraph(
        "<b>DISCLAIMER — Educational use only.</b> Forecasts are probabilistic outputs from "
        "statistical models fitted to historical price data. They do not constitute financial "
        "advice. EGX securities carry currency, political, and liquidity risk not fully captured "
        "by these models. Conformal calibration, when applied, is an empirical "
        "correction from past backtest folds, so nominal coverage (e.g. 90%) is "
        "still not guaranteed. The model-implied Sharpe ratio is derived from this simulation's own "
        "assumptions, not from a backtested track record. Stress scenarios are hypothetical "
        "\"what if\" analyses, not predictions. Consult a licensed financial advisor before "
        "investing.",
        ss["Disclaimer"]
    ))

    doc.build(story)
    return buf.getvalue()
