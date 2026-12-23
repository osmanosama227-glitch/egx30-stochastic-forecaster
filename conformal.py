"""
conformal.py — conformal calibration of forecast intervals (Phase C).

Why: Phase B's honest backtest showed the models' 90% prediction bands
only contained the outcome 76-84% of the time — overconfident intervals.
Conformal calibration measures that miss rate on PAST backtest folds and
widens (or, if bands were too wide, shrinks) future bands by the amount
needed to hit the nominal coverage on those folds.

Method (log space, terminal horizon):
  Interval score for level L with band [q_lo, q_hi] on a calibration fold:
      score = max(log q_lo - log y, log y - log q_hi)
  (negative when y is inside the band, by the log-distance to the nearer
  edge). delta_L = finite-sample corrected quantile of the scores at
  level ceil((n+1)*L)/n. Adjusted band:
      [q_lo * exp(-delta_L), q_hi * exp(+delta_L)]
  Delta may be negative (shrink an over-wide band); application floors
  the result so a band can never invert.

  Per-quantile adjustment (method="quantile", optional): for each
  quantile level q, shift_q = finite-sample corrected q-quantile of the
  calibration errors e_i = log y_i - log q_i, adjusted log-quantile =
  log q + shift_q, then monotone rearrangement (sort across q). This
  also corrects a systematically biased median and asymmetric tails,
  which a symmetric interval delta cannot. method="interval" (the
  DEFAULT) applies the symmetric delta per band pair instead (median
  untouched). Default chosen on evidence: on the Phase B synthetic
  series (17 outer folds), interval calibration moved 90% coverage
  0.71-0.94 -> 0.82-0.94 with CRPS roughly unchanged, while per-quantile
  shifts reached only 0.75-0.82 and worsened CRPS — with ~8-24
  calibration folds, estimating 7 separate shifts is too noisy.

  Recency weighting: calibration folds are weighted by exponential decay
  with a half-life in folds (default 12), so recent misses count more
  than old-regime misses. half_life_folds=None gives plain unweighted
  conformal. The finite-sample correction uses the raw fold count n
  either way (conservative under weighting).

Honesty limits (also stated in the UI/README): the textbook conformal
coverage guarantee requires exchangeability between calibration and
future outcomes. Markets violate that — regime change means yesterday's
miss distribution is not tomorrow's. Recency weighting mitigates, it
does not solve. This is an empirical correction measured out-of-sample
(see conformal_oos_evaluation), NOT a coverage guarantee. With few
calibration folds (< MIN_CALIBRATION_FOLDS) calibration refuses rather
than fabricating a delta from noise.

Calibration is for the TERMINAL price at the backtest horizon. When
applied to a forecast fan chart, shifts are scaled by sqrt(t/H) for
step t of horizon H (diffusion scaling approximation, documented in
apply_conformal_result).
"""

import hashlib
import json
import math

import numpy as np

MIN_CALIBRATION_FOLDS = 8
DEFAULT_HALF_LIFE_FOLDS = 12.0

QUANTILE_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
_Q_FIELD = {0.05: "p5", 0.10: "p10", 0.25: "p25", 0.50: "median_terminal",
            0.75: "p75", 0.90: "p90", 0.95: "p95"}
# Result-dict array keys for the same levels (live forecast dicts).
_RESULT_Q_KEY = {0.05: "p5", 0.10: "p10", 0.25: "p25", 0.50: "median",
                 0.75: "p75", 0.90: "p90", 0.95: "p95"}
INTERVALS = {0.50: (0.25, 0.75), 0.80: (0.10, 0.90), 0.90: (0.05, 0.95)}


# ─────────────────────────────────────────────
# CORE QUANTILE MATH
# ─────────────────────────────────────────────
def _finite_sample_level(level, n):
    """Conformal finite-sample corrected quantile level:
    ceil((n+1)*level)/n, capped at 1 (i.e. the max score)."""
    if n < 1:
        return 1.0
    return min(1.0, math.ceil((n + 1) * level) / n)


def conformal_quantile(values, level, weights=None):
    """Finite-sample corrected (optionally weighted) quantile of values.

    Unweighted: the k-th order statistic, k = ceil((n+1)*level) capped
    at n — the standard split-conformal correction.
    Weighted: smallest value whose cumulative normalised weight reaches
    the finite-sample corrected level ceil((n+1)*level)/n."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    if n == 0:
        return float("nan")
    adj = _finite_sample_level(level, n)
    if weights is None:
        k = min(n, max(1, math.ceil((n + 1) * level)))
        return float(np.sort(v)[k - 1])
    w = np.asarray(weights, dtype=float)
    if w.size != np.asarray(values).size:
        raise ValueError("weights must match values length")
    ok = np.isfinite(np.asarray(values, dtype=float)) & np.isfinite(w) & (w > 0)
    v, w = np.asarray(values, dtype=float)[ok], w[ok]
    if v.size == 0:
        return float("nan")
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cum, adj, side="left"))
    return float(v[min(idx, v.size - 1)])


def _recency_weights(n, half_life_folds):
    """Exponential decay weights, most recent fold (last) weight 1."""
    if half_life_folds is None or not np.isfinite(half_life_folds) or half_life_folds <= 0:
        return None
    age = np.arange(n - 1, -1, -1, dtype=float)  # last fold age 0
    return 0.5 ** (age / float(half_life_folds))


def _usable_records(records):
    """Successful, non-imputed fold records with a finite actual and at
    least the p5/p95/median terminal quantiles, sorted by fold."""
    out = []
    for r in records or []:
        if r.get("failed") or r.get("imputed"):
            continue
        actual = r.get("actual_terminal")
        if actual is None or not np.isfinite(actual) or actual <= 0:
            continue
        if not all(np.isfinite(r.get(_Q_FIELD[q], np.nan)) and r[_Q_FIELD[q]] > 0
                   for q in (0.05, 0.50, 0.95)):
            continue
        out.append(r)
    return sorted(out, key=lambda r: r.get("fold", 0))


def interval_scores(records, level):
    """Conformal interval scores for one level from fold records."""
    lo_q, hi_q = INTERVALS[level]
    scores = []
    for r in _usable_records(records):
        lo, hi, y = r[_Q_FIELD[lo_q]], r[_Q_FIELD[hi_q]], r["actual_terminal"]
        if np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi > 0:
            scores.append(max(math.log(lo) - math.log(y),
                              math.log(y) - math.log(hi)))
    return scores


def calibrate_conformal(records, half_life_folds=DEFAULT_HALF_LIFE_FOLDS,
                        method="interval", min_n=MIN_CALIBRATION_FOLDS):
    """Calibrate conformal adjustments from ONE model/strategy's fold
    records (past folds only — caller is responsible for that split;
    conformal_oos_evaluation does it leakage-safely).

    Returns a JSON-serialisable dict. status="INSUFFICIENT" (with reason)
    when fewer than min_n usable calibration folds — no delta is
    fabricated from too little data."""
    if method not in ("quantile", "interval"):
        raise ValueError(f"method must be 'quantile' or 'interval' (got {method!r})")
    usable = _usable_records(records)
    n = len(usable)
    base = dict(method=method, half_life_folds=half_life_folds,
                n_calibration=n,
                horizon=(usable[0].get("horizon") if usable else None),
                date_start=(usable[0].get("cutoff_date") if usable else None),
                date_end=(usable[-1].get("test_end_date") if usable else None))
    if n < min_n:
        return {**base, "status": "INSUFFICIENT",
                "reason": (f"only {n} usable calibration fold(s), need "
                           f">= {min_n} — run a longer backtest first"),
                "interval_deltas": {}, "quantile_shifts": {}}

    weights = _recency_weights(n, half_life_folds)

    interval_deltas = {}
    for level in INTERVALS:
        scores = interval_scores(usable, level)
        # interval_scores re-filters; weights align only if every usable
        # record contributed (p10/p90/p25/p75 present). Recompute aligned:
        lo_q, hi_q = INTERVALS[level]
        aligned, aligned_w = [], []
        for i, r in enumerate(usable):
            lo, hi = r.get(_Q_FIELD[lo_q]), r.get(_Q_FIELD[hi_q])
            if lo is not None and hi is not None and np.isfinite(lo) \
                    and np.isfinite(hi) and lo > 0 and hi > 0:
                aligned.append(max(math.log(lo) - math.log(r["actual_terminal"]),
                                   math.log(r["actual_terminal"]) - math.log(hi)))
                aligned_w.append(weights[i] if weights is not None else 1.0)
        interval_deltas[f"{level:.2f}"] = conformal_quantile(
            aligned, level, weights=(aligned_w if weights is not None else None))

    quantile_shifts = {}
    for q in QUANTILE_LEVELS:
        errors, ew = [], []
        for i, r in enumerate(usable):
            # Prefer the stored quantile_log_errors (actual logret minus
            # quantile logret == log y - log q); fall back to prices.
            stored = (r.get("quantile_log_errors") or {}).get(q)
            if stored is not None and np.isfinite(stored):
                errors.append(float(stored))
            else:
                v = r.get(_Q_FIELD[q])
                if v is None or not np.isfinite(v) or v <= 0:
                    continue
                errors.append(math.log(r["actual_terminal"]) - math.log(v))
            ew.append(weights[i] if weights is not None else 1.0)
        quantile_shifts[f"{q:.2f}"] = conformal_quantile(
            errors, q, weights=(ew if weights is not None else None))

    return {**base, "status": "OK", "reason": None,
            "interval_deltas": interval_deltas,
            "quantile_shifts": quantile_shifts,
            "finite_sample_levels": {
                f"{level:.2f}": _finite_sample_level(level, n)
                for level in INTERVALS}}


def calibration_version(calibration):
    """Short stable hash identifying a calibration (for cache/params
    keys). 'none' when there is no usable calibration."""
    if not calibration or calibration.get("status") != "OK":
        return "none"
    payload = json.dumps({k: calibration.get(k) for k in
                          ("method", "half_life_folds", "n_calibration",
                           "horizon", "date_start", "date_end",
                           "interval_deltas", "quantile_shifts")},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ─────────────────────────────────────────────
# APPLICATION
# ─────────────────────────────────────────────
def _shifts_for(calibration, quantiles):
    """Log-space shift per quantile level present in `quantiles`,
    according to the calibration method. Interval method: symmetric
    delta on each band pair, median shift 0."""
    if calibration.get("method") == "interval":
        shifts = {}
        for level, (lo_q, hi_q) in INTERVALS.items():
            delta = calibration["interval_deltas"].get(f"{level:.2f}", 0.0)
            shifts[lo_q] = -float(delta)
            shifts[hi_q] = +float(delta)
        shifts[0.50] = 0.0
        return {q: shifts.get(q, 0.0) for q in quantiles}
    return {q: float(calibration["quantile_shifts"].get(f"{q:.2f}", 0.0))
            for q in quantiles}


def apply_conformal_quantiles(quantiles, calibration):
    """Adjust {q: price or price-array} by the calibration, in log space,
    with monotone rearrangement across q (adjusted quantiles are sorted
    so p5 <= p10 <= ... <= p95 always, even if shifts cross). A negative
    interval delta shrinks the band but rearrangement + the p5/p95 floor
    below guarantee it never inverts. Insufficient calibration -> copy
    returned unchanged."""
    out = {q: (np.array(v, dtype=float) if np.ndim(v) else float(v))
           for q, v in quantiles.items()}
    if not calibration or calibration.get("status") != "OK":
        return out
    shifts = _shifts_for(calibration, out)
    adjusted = {q: v * math.exp(shifts[q]) if np.ndim(v) == 0
                else v * np.exp(shifts[q]) for q, v in out.items()}
    # Monotone rearrangement across quantile levels (per horizon step).
    qs = sorted(adjusted)
    stacked = np.stack([np.atleast_1d(adjusted[q]).astype(float) for q in qs])
    stacked = np.sort(stacked, axis=0)
    # Floor: keep every quantile strictly positive.
    stacked = np.maximum(stacked, 1e-12)
    return {q: (float(stacked[i][0]) if np.ndim(out[q]) == 0 else stacked[i])
            for i, q in enumerate(qs)}


def apply_conformal_result(result, calibration):
    """Return a NEW result dict with quantile curves conformally adjusted.

    Calibration is terminal-horizon; step t of H gets shift*sqrt(t/H)
    (diffusion scaling — early steps are widened less; an approximation,
    stated in README/UI). Mean path, prob_loss and ES are NOT adjusted
    (conformal here calibrates quantiles/intervals, not the mean).
    Records raw vs calibrated terminal intervals on the result."""
    out = dict(result)
    out["conformal"] = calibration
    raw = {}
    for q, key in _RESULT_Q_KEY.items():
        arr = result.get(key)
        if arr is not None and len(np.atleast_1d(arr)):
            raw[q] = float(np.asarray(arr, dtype=float)[-1])
    out["raw_terminal_interval"] = {
        "p5": raw.get(0.05), "median": raw.get(0.50), "p95": raw.get(0.95)}
    out["calibrated_terminal_interval"] = dict(out["raw_terminal_interval"])
    if not calibration or calibration.get("status") != "OK" or not raw:
        return out

    shifts = _shifts_for(calibration, raw)
    for q, key in _RESULT_Q_KEY.items():
        arr = result.get(key)
        if arr is None or not len(np.atleast_1d(arr)):
            continue
        arr = np.asarray(arr, dtype=float)
        horizon = len(arr)
        scale = np.sqrt(np.arange(1, horizon + 1) / horizon)
        out[key] = arr * np.exp(shifts[q] * scale)
    # Monotone rearrangement per step across present quantile curves.
    present = [(q, _RESULT_Q_KEY[q]) for q in QUANTILE_LEVELS
               if out.get(_RESULT_Q_KEY[q]) is not None]
    if len(present) > 1:
        stacked = np.stack([np.asarray(out[k], dtype=float) for _, k in present])
        stacked = np.maximum(np.sort(stacked, axis=0), 1e-12)
        for i, (_, k) in enumerate(present):
            out[k] = stacked[i]
    cal = {}
    for q, key in _RESULT_Q_KEY.items():
        arr = out.get(key)
        if arr is not None and len(np.atleast_1d(arr)):
            cal[q] = float(np.asarray(arr, dtype=float)[-1])
    out["calibrated_terminal_interval"] = {
        "p5": cal.get(0.05), "median": cal.get(0.50), "p95": cal.get(0.95)}
    return out


# ─────────────────────────────────────────────
# HONEST OUT-OF-SAMPLE EVALUATION
# ─────────────────────────────────────────────
def _score_quantiles(S0, actual, quantiles):
    """Coverage/width/pinball/CRPS for one terminal forecast. Local copy
    of the scoring definitions (backtest.py is the canonical scorer for
    raw folds; duplicated here in miniature to avoid a circular import —
    backtest does not import conformal)."""
    y_log = math.log(actual / S0)
    out = {}
    for level, (lo_q, hi_q) in INTERVALS.items():
        if lo_q in quantiles and hi_q in quantiles:
            out[f"coverage{int(level*100)}"] = float(
                quantiles[lo_q] <= actual <= quantiles[hi_q])
    if 0.05 in quantiles and 0.95 in quantiles:
        out["width90_pct"] = (quantiles[0.95] - quantiles[0.05]) / S0 * 100.0
    for q in (0.05, 0.50, 0.95):
        if q in quantiles and quantiles[q] > 0:
            d = y_log - math.log(quantiles[q] / S0)
            out[f"pinball{int(q*100)}"] = float(max(q * d, (q - 1.0) * d))
    # CRPS quantile-grid approximation (2 * integral of pinball), price/S0.
    items = sorted((q, v / S0) for q, v in quantiles.items() if v > 0)
    if len(items) >= 2:
        qs = np.array([q for q, _ in items])
        losses = np.array([max(q * (actual / S0 - v), (q - 1.0) * (actual / S0 - v))
                           for q, v in items])
        out["crps"] = float(2.0 * np.trapezoid(losses, qs))
    return out


def _aggregate(scores):
    keys = ("coverage50", "coverage80", "coverage90", "width90_pct",
            "pinball5", "pinball50", "pinball95", "crps")
    out = {}
    for k in keys:
        vals = [s[k] for s in scores if k in s and np.isfinite(s[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def _record_quantiles(rec):
    return {q: float(rec[_Q_FIELD[q]]) for q in QUANTILE_LEVELS
            if rec.get(_Q_FIELD[q]) is not None
            and np.isfinite(rec[_Q_FIELD[q]]) and rec[_Q_FIELD[q]] > 0}


def _conformal_oos_for_records(records, burn_in, half_life_folds, method):
    """Nested evaluation for ONE model/strategy's records: outer fold f
    is calibrated ONLY on records with fold < f (expanding calibration
    set, recency-weighted). Returns (before_scores, after_scores,
    deltas90, n_outer)."""
    usable = _usable_records(records)
    folds = sorted({r["fold"] for r in usable})
    outer = [f for i, f in enumerate(folds) if i >= burn_in]
    before, after, deltas = [], [], []
    by_fold = {r["fold"]: r for r in usable}
    for f in outer:
        prior = [r for r in usable if r["fold"] < f]
        calib = calibrate_conformal(prior, half_life_folds=half_life_folds,
                                    method=method)
        rec = by_fold[f]
        quantiles = _record_quantiles(rec)
        before.append(_score_quantiles(rec["S0"], rec["actual_terminal"], quantiles))
        adjusted = apply_conformal_quantiles(quantiles, calib)
        after.append(_score_quantiles(rec["S0"], rec["actual_terminal"], adjusted))
        if calib.get("status") == "OK":
            deltas.append(calib["interval_deltas"].get("0.90", float("nan")))
    return before, after, deltas, len(outer)


def conformal_oos_evaluation(fold_records, burn_in=8,
                             half_life_folds=DEFAULT_HALF_LIFE_FOLDS,
                             method="interval", include_ensemble=True):
    """Leakage-safe proof of conformal calibration on backtest folds.

    For every model (and, with include_ensemble, the Weighted/Equal
    ensemble strategies rebuilt via backtest.ensemble_oos_evaluation
    with burn_in=0 so ensemble records exist for every fold — their
    weights still come only from past folds), outer folds after burn_in
    are scored raw vs conformally calibrated, calibration using only
    earlier folds. Ensemble fold quantiles are Vincentized (weighted
    quantile averages) while the live ensemble is a pooled mixture —
    calibration transfer is therefore approximate, stated in the note.

    Returns dict(burn_in, n_outer_folds, method, half_life_folds,
    models={name: {before, after, n_outer, mean_delta90}}, note)."""
    note = ("Calibration for outer fold f uses only folds < f "
            "(recency-weighted, finite-sample corrected); raw vs "
            "calibrated are scored on the same outer folds. Conformal "
            "coverage guarantees need exchangeability, which markets "
            "violate under regime change — treat this as an empirical "
            "correction with binomial uncertainty from the outer-fold "
            "count, not a guarantee. Ensemble records here are "
            "Vincentized quantile averages; the live pooled-mixture "
            "ensemble may need slightly different deltas.")
    records = list(fold_records or [])
    names = []
    for r in records:
        if r["model"] not in names:
            names.append(r["model"])
    grouped = {name: [r for r in records if r["model"] == name]
               for name in names}

    if include_ensemble:
        try:
            import backtest as _bt
            ens = _bt.ensemble_oos_evaluation(records, burn_in=0)
            for rec in ens.get("outer_fold_records", []):
                grouped.setdefault(rec["model"], []).append(rec)
        except Exception:
            pass  # ensemble section is additive; per-model proof stands

    models = {}
    n_outer_max = 0
    for name, recs in grouped.items():
        before, after, deltas, n_outer = _conformal_oos_for_records(
            recs, burn_in, half_life_folds, method)
        if n_outer == 0:
            continue
        n_outer_max = max(n_outer_max, n_outer)
        models[name] = dict(before=_aggregate(before),
                            after=_aggregate(after),
                            n_outer=n_outer,
                            mean_delta90=(float(np.nanmean(deltas))
                                          if deltas else float("nan")))
    return dict(burn_in=burn_in, n_outer_folds=n_outer_max, method=method,
                half_life_folds=half_life_folds, models=models, note=note)
