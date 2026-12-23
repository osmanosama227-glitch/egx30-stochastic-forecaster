"""
backtest.py — walk-forward, out-of-sample backtesting for the EGX30 Stochastic Forecaster
model engine (common.py). Phase B core.

Design constraints (no look-ahead bias):
  - Each fold trains on an EXPANDING window that ends strictly before the test
    window: train_prices = prices.iloc[:cutoff+1],
    test = prices.iloc[cutoff+1 : cutoff+1+test_horizon]. Test windows are
    non-overlapping and anchored to the end of the series.
  - The model functions in common.py are called exactly the way the live
    Forecast page calls them — same signature, same calibration path — so the
    backtest measures the real forecasting pipeline, not a simplified stand-in.
  - regime detection / drift calibration inside each run_* function only ever
    see train_prices (data up to and including the cutoff), never the test window.

Scoring (Phase B):
  - Primary target is the TERMINAL price at the horizon. Per-fold rmse_pct /
    mae_pct / mape_pct are terminal errors of the forecast MEAN, in % of the
    cutoff price S0 (mape: % of the actual). With one terminal observation
    per fold, fold rmse_pct == fold mae_pct == |mean - actual| / S0 * 100;
    they differ only after aggregation (metrics rmse_pct is the RMS of the
    per-fold pct errors, mae_pct their mean). rmse_path_pct keeps the legacy
    pooled-over-the-path error for continuity.
  - Distributional scores are in log-return units where stated: pinball loss
    at the 5/50/95% quantiles, interval coverage 50/80/90%, and CRPS
    normalised by S0 (price units / S0, dimensionless). CRPS is computed from
    the terminal samples retained in res["paths"] — _summarize retains up to
    RETAINED_PATHS=1000 paths (Phase C), so crps_method is "paths<N>" with
    N the retained count; with <20 retained samples it falls back to a quantile-grid
    pinball integral (crps_method "quantile_grid", tail-truncated, approx).
  - Directional accuracy uses the sign of the forecast MEDIAN vs S0. Naive
    (flat persistence) has no directional call: directional_hit is None and
    directional_accuracy is NaN (n/a), never 0 or 0.5.
  - Failure penalisation (paired common folds): a failed (model, fold) is
    imputed, for metrics aggregation only, with the WORST successful loss
    among all models on that same fold (squared/log/pinball/CRPS/pct errors,
    coverage=False, directional miss). The fold record is marked
    imputed=True and keeps failed=True / error; n_folds_used counts only
    genuine successes, n_folds_failed the failures. A model that fails every
    fold gets NaN metrics. Without this, a model could improve its average
    by crashing on hard folds.
  - Diebold-Mariano vs Naive on paired per-fold squared log errors
    (imputed losses included). Negative dm_stat = model loss below Naive.
  - ensemble_oos_evaluation() scores the ensemble itself out-of-sample:
    weights for outer fold f come only from folds < f (burn-in first), so
    the ensemble number is leakage-safe by construction.

Randomness: seeded common random numbers — every model on fold f starts
from the identical stream SeedSequence([seed, f]). Models consume the
stream differently (different draw shapes/counts), so this aligns stream
starts, it does not make draws literally identical across models.

Warnings raised inside a model run are captured (never blanket-ignored)
and surfaced in warnings_list, deduplicated per (model, category, message),
and on the fold record's "warnings" list. Convergence/fallback state is
additionally recorded via res["status"] / res["model_actual"].

This module deliberately does NOT try to backtest the Ensemble's shock-scenario
path (apply_shocks) — shocks are user-hypothetical "what if" events, not
something that occurred historically, so there is nothing to validate them
against. The (unshocked) ensemble is evaluated by ensemble_oos_evaluation().
"""

import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd

import common as c

MODEL_FUNCS = {
    "GBM":            c.run_gbm,
    "GARCH":          c.run_garch,
    "Jump-Diffusion": c.run_jump_diffusion,
    "ARIMA":          c.run_arima,
    "Heston":         c.run_heston,
    "Regime-Switching": c.run_regime_switching,
}

NAIVE_KEY = "Naive"
DRIFT_KEY = "Drift RW"
BASELINE_KEYS = (NAIVE_KEY, DRIFT_KEY)

# Terminal quantile levels scored per fold, and the result-dict key each
# comes from. "median" is the 0.5 quantile.
_Q_KEYS = [(0.05, "p5"), (0.10, "p10"), (0.25, "p25"), (0.50, "median"),
           (0.75, "p75"), (0.90, "p90"), (0.95, "p95")]

# Loss fields imputed with the worst same-fold loss when a model fails.
_IMPUTE_WORST = ("rmse_pct", "mae_pct", "mape_pct", "rmse_path_pct",
                 "sq_log_error", "abs_log_error",
                 "pinball5", "pinball50", "pinball95", "crps", "width90_pct")


# ─────────────────────────────────────────────
# PUBLIC SCORING HELPERS
# ─────────────────────────────────────────────
def pinball_loss(q, actual, forecast):
    """Pinball (quantile) loss at level q: max(q*d, (q-1)*d), d=actual-forecast.
    Units are whatever actual/forecast are in (here: log returns)."""
    d = float(actual) - float(forecast)
    return float(max(q * d, (q - 1.0) * d))


def crps_from_samples(samples, actual):
    """Empirical CRPS of a sample forecast: E|X-y| - 0.5*E|X-X'|.
    Units are the samples' units (here normalised by S0 before calling)."""
    x = np.sort(np.asarray(samples, dtype=float))
    x = x[np.isfinite(x)]
    if x.size == 0 or not np.isfinite(actual):
        return float("nan")
    n = x.size
    idx = np.arange(1, n + 1)
    pair = 2.0 * float(np.sum((2 * idx - n - 1) * x)) / (n * n)  # E|X-X'|
    return float(np.mean(np.abs(x - float(actual))) - 0.5 * pair)


def crps_from_quantiles(quantiles, actual):
    """CRPS approx from a quantile grid {q: value} via the pinball integral
    CRPS = 2 * int_0^1 pinball_q dq, trapezoid over the available grid.
    Tail-truncated (grid spans 0.05..0.95), so it slightly understates the
    true CRPS — an approximation, labelled crps_method="quantile_grid"."""
    items = sorted((float(q), float(v)) for q, v in quantiles.items()
                   if np.isfinite(v))
    if len(items) < 2 or not np.isfinite(actual):
        return float("nan")
    qs = np.array([q for q, _ in items])
    losses = np.array([pinball_loss(q, actual, v) for q, v in items])
    return float(2.0 * np.trapezoid(losses, qs))


def interval_coverage(actual, lower, upper):
    """True iff actual lies inside [lower, upper] (inclusive)."""
    return bool(lower <= actual <= upper)


def diebold_mariano(loss_a, loss_b):
    """Two-sided Diebold-Mariano test on paired losses (a vs b).

    d = loss_a - loss_b per fold; stat = mean(d) / (sd(d)/sqrt(n)) with
    sd ddof=1; p from the normal approximation. Non-finite pairs are
    dropped. n < 3 -> p_value NaN (normal approx not credible; stat still
    reported when computable). Zero-variance d: stat 0/p 1 if mean(d)==0,
    else +/-inf / p 0. Returns dict(stat, p_value, n, mean_diff).
    Negative stat means A's losses are lower (A better) when a=model,
    b=Naive."""
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    n = int(d.size)
    if n == 0:
        return dict(stat=float("nan"), p_value=float("nan"), n=0,
                    mean_diff=float("nan"))
    mean_diff = float(np.mean(d))
    if n < 2:
        return dict(stat=float("nan"), p_value=float("nan"), n=n,
                    mean_diff=mean_diff)
    sd = float(np.std(d, ddof=1))
    if sd == 0.0:
        stat = 0.0 if mean_diff == 0.0 else math.copysign(math.inf, mean_diff)
        p = 1.0 if mean_diff == 0.0 else 0.0
        return dict(stat=stat, p_value=(p if n >= 3 else float("nan")), n=n,
                    mean_diff=mean_diff)
    stat = mean_diff / (sd / math.sqrt(n))
    if n < 3:
        p = float("nan")
    else:
        p = float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(stat) / math.sqrt(2.0)))))
    return dict(stat=float(stat), p_value=p, n=n, mean_diff=mean_diff)


# ─────────────────────────────────────────────
# BASELINES
# ─────────────────────────────────────────────
def _run_naive(prices, horizon, n_paths, inflation_daily=0.0, user_sentiment=0.0, shock_configs=None, rng=None):
    """Naive persistence baseline: forecast = S_cutoff, flat for the whole
    horizon ('tomorrow looks like today'). Degenerate quantiles (all S0),
    prob_loss 0.5 by convention (no directional/distributional call),
    ES95 0, MC-SE 0. The reference every model's skill is measured against."""
    S0 = float(prices.iloc[-1])
    sims = np.full((horizon, max(1, int(n_paths))), S0)
    result = c._summarize(sims, 0.0, 0.0, S0, model_actual=NAIVE_KEY,
                          status="OK", fallback_reason=None)
    result["prob_loss"] = 0.5  # _summarize would say 0.0 (never below S0)
    return result, "naive"


def _run_drift_rw(prices, horizon, n_paths, inflation_daily=0.0, user_sentiment=0.0, shock_configs=None, rng=None):
    """Random-walk-with-drift baseline: constant shrunk drift from
    common.calibrate_drift (mu = E[log return], same estimator/shrinkage as
    every model) and historical sigma, Normal innovations, seeded via rng.
    Unlike the models the drift is NOT decayed — a pure RW-with-drift is the
    honest 'drift + noise, nothing else' reference a model must beat to
    claim its extra structure helps."""
    _rand = rng if rng is not None else np.random
    lr = np.log(prices / prices.shift(1)).dropna()
    mu, sigma, regime, _ = c.calibrate_drift(lr, inflation_daily, user_sentiment)
    S0 = float(prices.iloc[-1])
    eps = _rand.normal(0, 1, (horizon, max(1, int(n_paths))))
    sims = S0 * np.exp(np.cumsum(mu + sigma * eps, axis=0))
    result = c._summarize(sims, mu, sigma, S0, model_actual=DRIFT_KEY,
                          status="OK", fallback_reason=None)
    return result, regime


# Registered like any other model so they flow through the exact same
# walk-forward loop, fold bookkeeping, and metrics computation — no
# special-cased evaluation path that could diverge from how real models
# are scored.
MODEL_FUNCS[NAIVE_KEY] = _run_naive
MODEL_FUNCS[DRIFT_KEY] = _run_drift_rw


def _fold_cutoffs(n, n_folds, test_horizon, min_train):
    """Non-overlapping test windows anchored to the end of the series, each
    preceded by an expanding training window of at least min_train points.
    Returns a list of cutoff indices (last index INCLUDED in training)."""
    cutoffs = []
    for i in range(n_folds):
        cutoff = n - (n_folds - i) * test_horizon - 1
        if cutoff >= min_train - 1 and cutoff + 1 + test_horizon <= n:
            cutoffs.append(cutoff)
    return cutoffs


# ─────────────────────────────────────────────
# PER-FOLD SCORING
# ─────────────────────────────────────────────
def _terminal_quantiles(res):
    """{q: terminal price} from a model result dict. Falls back to the mean
    path for a missing median, and interpolates p10/p90 from neighbours for
    older result dicts that lack them."""
    out = {}
    for q, key in _Q_KEYS:
        arr = res.get(key)
        if arr is not None and len(np.atleast_1d(arr)):
            out[q] = float(np.asarray(arr, dtype=float)[-1])
    if 0.50 not in out and res.get("mean") is not None:
        out[0.50] = float(np.asarray(res["mean"], dtype=float)[-1])
    for q, lo, hi in ((0.10, 0.05, 0.25), (0.90, 0.75, 0.95)):
        if q not in out and lo in out and hi in out:
            out[q] = out[lo] + (out[hi] - out[lo]) * (q - lo) / (hi - lo)
    return out


def _score_terminal(S0, actual_terminal, mean_terminal, quantiles,
                    prob_loss=np.nan, samples=None, directional=True):
    """All terminal scoring fields for one (forecast, actual) pair.
    quantiles: {q: price}. samples: retained terminal price samples or
    None. directional=False (Naive) forces directional_hit None."""
    actual_logret = math.log(actual_terminal / S0)
    median_terminal = quantiles.get(0.50, mean_terminal)
    median_logret = math.log(median_terminal / S0)
    q_logret = {q: math.log(v / S0) for q, v in quantiles.items() if v > 0}
    quantile_log_errors = {q: actual_logret - lr for q, lr in q_logret.items()}

    def _pin(q):
        return pinball_loss(q, actual_logret, q_logret[q]) if q in q_logret else np.nan

    def _cov(lo_q, hi_q):
        if lo_q in quantiles and hi_q in quantiles:
            return interval_coverage(actual_terminal, quantiles[lo_q], quantiles[hi_q])
        return None

    if samples is not None and len(np.atleast_1d(samples)) >= 20:
        samples = np.asarray(samples, dtype=float)
        crps = crps_from_samples(samples / S0, actual_terminal / S0)
        # _summarize retains up to RETAINED_PATHS paths: sample estimate.
        crps_method = f"paths{int(samples.size)}"
    else:
        crps = crps_from_quantiles(
            {q: v / S0 for q, v in quantiles.items()}, actual_terminal / S0)
        crps_method = "quantile_grid"

    actual_dir = np.sign(actual_terminal - S0)
    if not directional or actual_dir == 0:
        hit = None
    else:
        hit = bool(np.sign(median_terminal - S0) == actual_dir)

    err = mean_terminal - actual_terminal
    return dict(
        actual_terminal=float(actual_terminal),
        mean_terminal=float(mean_terminal),
        median_terminal=float(median_terminal),
        p5=quantiles.get(0.05, np.nan), p10=quantiles.get(0.10, np.nan),
        p25=quantiles.get(0.25, np.nan), p75=quantiles.get(0.75, np.nan),
        p90=quantiles.get(0.90, np.nan), p95=quantiles.get(0.95, np.nan),
        prob_loss=float(prob_loss) if prob_loss is not None else np.nan,
        rmse_pct=abs(err) / S0 * 100.0,
        mae_pct=abs(err) / S0 * 100.0,
        mape_pct=abs(err) / actual_terminal * 100.0,
        sq_log_error=(actual_logret - median_logret) ** 2,
        abs_log_error=abs(actual_logret - median_logret),
        log_residual=actual_logret - median_logret,
        quantile_log_errors=quantile_log_errors,
        coverage50=_cov(0.25, 0.75), coverage80=_cov(0.10, 0.90),
        coverage90=_cov(0.05, 0.95),
        width90_pct=((quantiles[0.95] - quantiles[0.05]) / S0 * 100.0
                     if 0.95 in quantiles and 0.05 in quantiles else np.nan),
        pinball5=_pin(0.05), pinball50=_pin(0.50), pinball95=_pin(0.95),
        crps=crps, crps_method=crps_method,
        directional_hit=hit,
    )


def _blank_record(model, fold, cutoff_date, test_end_date, S0, seed, horizon):
    """Fold-record template with every contract field present (NaN/None),
    so failed folds have exactly the same shape as successful ones."""
    return dict(
        model=model, fold=fold, cutoff_date=cutoff_date,
        test_end_date=test_end_date, S0=S0,
        actual_terminal=np.nan, mean_terminal=np.nan, median_terminal=np.nan,
        p5=np.nan, p10=np.nan, p25=np.nan, p75=np.nan, p90=np.nan, p95=np.nan,
        prob_loss=np.nan, model_actual=None, status=None,
        failed=True, error=None, imputed=False, seed=int(seed),
        horizon=int(horizon),
        rmse_pct=np.nan, mae_pct=np.nan, mape_pct=np.nan, rmse_path_pct=np.nan,
        sq_log_error=np.nan, abs_log_error=np.nan, log_residual=np.nan,
        quantile_log_errors={},
        coverage50=None, coverage80=None, coverage90=None,
        width90_pct=np.nan, pinball5=np.nan, pinball50=np.nan, pinball95=np.nan,
        crps=np.nan, crps_method=None, mc_se_pct=np.nan,
        directional_hit=None, warnings=[],
    )


def _impute_failures(fold_records):
    """Paired-common-fold failure penalisation, in place: each failed
    record gets the worst successful same-fold loss (see module docstring)
    and imputed=True. Folds where every model failed stay unimputed."""
    by_fold = {}
    for rec in fold_records:
        by_fold.setdefault(rec["fold"], []).append(rec)
    for fold, recs in by_fold.items():
        ok = [r for r in recs if not r["failed"]]
        failed = [r for r in recs if r["failed"]]
        if not ok or not failed:
            continue
        for rec in failed:
            for field in _IMPUTE_WORST:
                vals = [r[field] for r in ok
                        if r.get(field) is not None and np.isfinite(r[field])]
                if vals:
                    rec[field] = float(max(vals))
            rec["coverage50"] = rec["coverage80"] = rec["coverage90"] = False
            if rec.get("actual_terminal") is not None and np.isfinite(rec["actual_terminal"]):
                rec["directional_hit"] = (False if rec["actual_terminal"] != rec["S0"]
                                          else None)
            rec["imputed"] = True


# ─────────────────────────────────────────────
# METRICS AGGREGATION
# ─────────────────────────────────────────────
def _finite_vals(recs, field):
    return [float(r[field]) for r in recs
            if r.get(field) is not None and np.isfinite(r[field])]


def metrics_from_fold_records(records):
    """Aggregate fold records (from walk_forward_backtest, or a subset of
    them, or ensemble outer-fold records) into per-model metrics.

    Aggregation over successful + imputed folds (failed-unimputed folds
    contribute nothing but the failure count):
      rmse_pct / rmse_path_pct = RMS of per-fold pct errors;
      mae_pct / mape_pct / width90_pct / pinball* / crps / mc_se_pct = mean;
      log_rmse = sqrt(mean sq_log_error); coverage* = mean of bools;
      directional_accuracy = mean of non-None hits (NaN if none, e.g. Naive);
      dm_* = Diebold-Mariano of this model's sq_log_error vs Naive's, paired
      by fold (NaN for Naive itself or when Naive is absent).
    n_folds_used = genuine successes; n_folds_failed = failures (imputed or
    not); a model with no successful fold gets NaN metrics."""
    records = list(records)
    models = []
    for r in records:
        if r["model"] not in models:
            models.append(r["model"])
    naive_by_fold = {r["fold"]: r for r in records if r["model"] == NAIVE_KEY}

    metrics = {}
    for mname in models:
        recs = [r for r in records if r["model"] == mname]
        used = [r for r in recs if not r["failed"]]
        scored = [r for r in recs if not r["failed"] or r.get("imputed")]
        m = dict(n_folds_used=len(used),
                 n_folds_failed=sum(1 for r in recs if r["failed"]),
                 n_folds_total=len(recs))
        if not used:
            for k in ("rmse_pct", "mae_pct", "mape_pct", "rmse_path_pct",
                      "log_rmse", "directional_accuracy", "coverage50",
                      "coverage80", "coverage90", "width90_pct", "pinball5",
                      "pinball50", "pinball95", "crps", "mc_se_pct"):
                m[k] = float("nan")
            m["crps_method"] = None
        else:
            def _rms(field):
                v = _finite_vals(scored, field)
                return float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")

            def _mean(field):
                v = _finite_vals(scored, field)
                return float(np.mean(v)) if v else float("nan")

            def _cov(field):
                v = [r[field] for r in scored if r.get(field) is not None]
                return float(np.mean(v)) if v else float("nan")

            m.update(
                rmse_pct=_rms("rmse_pct"), mae_pct=_mean("mae_pct"),
                mape_pct=_mean("mape_pct"), rmse_path_pct=_rms("rmse_path_pct"),
                log_rmse=(float(np.sqrt(np.mean(_finite_vals(scored, "sq_log_error"))))
                          if _finite_vals(scored, "sq_log_error") else float("nan")),
                coverage50=_cov("coverage50"), coverage80=_cov("coverage80"),
                coverage90=_cov("coverage90"), width90_pct=_mean("width90_pct"),
                pinball5=_mean("pinball5"), pinball50=_mean("pinball50"),
                pinball95=_mean("pinball95"), crps=_mean("crps"),
                mc_se_pct=_mean("mc_se_pct"),
            )
            hits = [r["directional_hit"] for r in scored
                    if r.get("directional_hit") is not None]
            m["directional_accuracy"] = float(np.mean(hits)) if hits else float("nan")
            methods = [r["crps_method"] for r in used if r.get("crps_method")]
            m["crps_method"] = Counter(methods).most_common(1)[0][0] if methods else None

        if mname == NAIVE_KEY or not naive_by_fold:
            m.update(dm_stat_vs_naive=float("nan"), dm_p_vs_naive=float("nan"),
                     dm_n_vs_naive=float("nan"))
        else:
            pairs = [(r["sq_log_error"], naive_by_fold[r["fold"]]["sq_log_error"])
                     for r in scored if r["fold"] in naive_by_fold]
            dm = diebold_mariano([p[0] for p in pairs], [p[1] for p in pairs])
            m.update(dm_stat_vs_naive=dm["stat"], dm_p_vs_naive=dm["p_value"],
                     dm_n_vs_naive=dm["n"])
        metrics[mname] = m
    return metrics


# ─────────────────────────────────────────────
# WALK-FORWARD BACKTEST
# ─────────────────────────────────────────────
def walk_forward_backtest(prices, model_names, n_folds=25, test_horizon=10,
                           min_train=250, n_paths_bt=1000, inflation_daily=0.0,
                           progress_cb=None, include_naive=True,
                           include_drift=True, seed=42):
    """Expanding-window walk-forward backtest. Returns
    (metrics, fold_records, warnings_list). See module docstring for the
    scoring definitions.

    Defaults (Phase B): 25 non-overlapping folds x 10-day horizon,
    min_train=250 enforced, 1000 paths per (model, fold) — Phase D default lowered from 2000 because ARIMA order selection + regime-switching fits dominate runtime (~1 min at defaults); raise paths in UI for finer Monte Carlo error.
    include_naive / include_drift: always compute the Naive persistence and
    Drift RW baselines alongside the requested models (skill reference /
    drift reference), even if not listed in model_names.
    seed: common random numbers — identical SeedSequence([seed, fold])
    stream start for every model on a fold (consumption differs by model).
    """
    if test_horizon < 1 or n_folds < 1 or min_train < 2 or n_paths_bt < 1:
        raise ValueError("n_folds/test_horizon/n_paths_bt must be >= 1 and "
                         "min_train >= 2")
    warn_list = []
    unknown = [m for m in model_names if m not in MODEL_FUNCS]
    if unknown:
        warn_list.append(f"Unknown model(s) skipped: {unknown}. Valid models: {list(MODEL_FUNCS)}.")
    run_names = []
    for m in model_names:
        if m in MODEL_FUNCS and m not in run_names:
            run_names.append(m)
    if include_naive and NAIVE_KEY not in run_names:
        run_names.append(NAIVE_KEY)
    if include_drift and DRIFT_KEY not in run_names:
        run_names.append(DRIFT_KEY)

    if not run_names:
        warn_list.append("No valid models to backtest.")
        return {}, [], warn_list

    n = len(prices)
    cutoffs = _fold_cutoffs(n, n_folds, test_horizon, min_train)
    if len(cutoffs) == 0:
        warn_list.append(
            f"Not enough history for any backtest fold: need at least "
            f"min_train ({min_train}) + test_horizon ({test_horizon}) trading "
            f"days, have {n}. Reduce n_folds / test_horizon / min_train, or "
            f"pick a longer date range."
        )
        return {}, [], warn_list
    if len(cutoffs) < n_folds:
        warn_list.append(
            f"Only {len(cutoffs)} of {n_folds} requested folds fit in the "
            f"available history ({n} trading days) — using {len(cutoffs)}."
        )

    def _date_str(idx):
        ts = prices.index[idx]
        return str(ts.date()) if hasattr(ts, "date") else str(ts)

    fold_records = []
    total_steps = len(cutoffs) * len(run_names)
    step = 0
    seen_warnings = set()

    for fold_i, cutoff in enumerate(cutoffs):
        train_prices = prices.iloc[:cutoff + 1]
        actual = prices.iloc[cutoff + 1: cutoff + 1 + test_horizon]
        S0_cutoff = float(train_prices.iloc[-1])
        if len(actual) < test_horizon:
            continue  # incomplete tail window; _fold_cutoffs guard prevents this
        actual_v = actual.values.astype(float)
        actual_terminal = float(actual_v[-1])

        for mname in run_names:
            step += 1
            if progress_cb:
                progress_cb(step / total_steps, f"Fold {fold_i+1}/{len(cutoffs)} · {mname}")
            fn = MODEL_FUNCS[mname]
            # CRN: same stream start for every model on this fold.
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), fold_i]))
            rec = _blank_record(mname, fold_i, _date_str(cutoff),
                                _date_str(cutoff + test_horizon),
                                S0_cutoff, seed, test_horizon)
            rec["actual_terminal"] = actual_terminal
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res, _regime = fn(train_prices, test_horizon, n_paths_bt,
                                      inflation_daily, 0.0, [], rng=rng)
                for w in caught:
                    msg = f"{w.category.__name__}: {w.message}"
                    rec["warnings"].append(msg)
                    key = (mname, msg)
                    if key not in seen_warnings:
                        seen_warnings.add(key)
                        warn_list.append(
                            f"{mname} fold {fold_i+1} warning — {msg} "
                            f"(further identical warnings suppressed)")
                mean_path = np.asarray(res["mean"], dtype=float)
                quantiles = _terminal_quantiles(res)
                paths = res.get("paths")
                samples = (np.asarray(paths, dtype=float)[-1, :]
                           if paths is not None and np.ndim(paths) == 2 else None)
                rec.update(_score_terminal(
                    S0_cutoff, actual_terminal, float(mean_path[-1]), quantiles,
                    prob_loss=res.get("prob_loss"), samples=samples,
                    directional=(mname != NAIVE_KEY)))
                rec["rmse_path_pct"] = float(
                    np.sqrt(np.mean((mean_path - actual_v) ** 2)) / S0_cutoff * 100.0)
                mc_se = res.get("mc_se_terminal_mean")
                rec["mc_se_pct"] = (float(mc_se) / S0_cutoff * 100.0
                                    if mc_se is not None and np.isfinite(mc_se)
                                    else np.nan)
                rec["model_actual"] = res.get("model_actual", mname)
                rec["status"] = res.get("status", "OK")
                rec["failed"] = False
                rec["error"] = None
            except Exception as e:
                rec["failed"] = True
                rec["error"] = f"{type(e).__name__}: {e}"
                rec["status"] = "FAILED"
                warn_list.append(f"{mname} failed on fold {fold_i+1} "
                                 f"({rec['cutoff_date']}): {e}")
            fold_records.append(rec)

    if not fold_records:
        warn_list.append("No fold produced a result — backtest could not run.")
        return {}, [], warn_list

    _impute_failures(fold_records)
    metrics = metrics_from_fold_records(fold_records)
    return metrics, fold_records, warn_list


# ─────────────────────────────────────────────
# ENSEMBLE WEIGHTS + PERFORMANCE SCORES
# ─────────────────────────────────────────────
def _error_metric(metrics, candidates):
    """Pick ONE comparable error field for all candidates: log_rmse when
    every candidate (and Naive, if present) has a finite positive value,
    else rmse_pct. Returns (field, {model: error}) for valid candidates."""
    def _valid(m, field):
        v = metrics.get(m, {})
        err = v.get(field)
        return (v.get("n_folds_used", 1) > 0 and err is not None
                and np.isfinite(err) and err > 0)
    for field in ("log_rmse", "rmse_pct"):
        # Phase B fix: one unknown candidate must not force every model
        # onto the fallback field — choose log_rmse when Naive (if present)
        # and at least one candidate have it; invalid candidates are
        # simply absent from errors (unknown / zero weight downstream).
        if candidates and any(_valid(m, field) for m in candidates) and (
                NAIVE_KEY not in metrics or _valid(NAIVE_KEY, field)
                or field == "rmse_pct"):
            return field, {m: float(metrics[m][field]) for m in candidates
                           if _valid(m, field)}
    field = "rmse_pct"
    return field, {m: float(metrics[m][field]) for m in candidates
                   if _valid(m, field)}


def compute_backtest_weights(metrics, exclude_naive=True, shrink=0.5, cap=0.40):
    """Out-of-sample ensemble weights from walk-forward metrics.

    Method (Phase B): inverse-MSE weights w ∝ 1/error^2, error = log_rmse
    when available for all candidates else rmse_pct; models worse than
    Naive (same error field) get weight 0 — unless ALL candidates are worse
    than Naive, in which case all stay eligible (an ensemble of the least
    bad, equally shrunk, beats no ensemble); then shrinkage toward equal
    weight among the survivors, w = shrink*w_inv + (1-shrink)/N; then an
    iterative cap: no survivor above cap (effective cap max(cap, 1/N), so
    N=1 -> 1.0 and N=2 -> 0.5), excess redistributed proportionally to the
    uncapped survivors and re-capped until stable.

    exclude_naive=True (default) excludes BOTH baselines (Naive and
    Drift RW): they are comparison references, not ensemble candidates.
    Pass False only to deliberately include them as weighted members.
    Returns {model: weight} including explicit 0.0 for worse-than-Naive
    models, or None if no candidate has valid folds (caller falls back to
    equal weighting, not a fabricated number)."""
    if not (0.0 <= shrink <= 1.0):
        raise ValueError(f"shrink must be in [0, 1] (got {shrink})")
    if not (0.0 < cap <= 1.0):
        raise ValueError(f"cap must be in (0, 1] (got {cap})")
    candidates = [m for m in metrics
                  if not (exclude_naive and m in BASELINE_KEYS)]
    field, errors = _error_metric(metrics, candidates)
    if not errors:
        return None

    naive_err = metrics.get(NAIVE_KEY, {}).get(field)
    survivors = dict(errors)
    zeroed = []
    if naive_err is not None and np.isfinite(naive_err) and naive_err > 0:
        better = {m: e for m, e in errors.items() if e <= naive_err}
        if better:
            zeroed = [m for m in errors if m not in better]
            survivors = better
        # else: all worse than Naive — keep all eligible (documented above).

    inv = {m: 1.0 / e ** 2 for m, e in survivors.items()}
    total = sum(inv.values())
    n_surv = len(survivors)
    w = {m: shrink * (v / total) + (1.0 - shrink) / n_surv
         for m, v in inv.items()}

    cap_eff = max(cap, 1.0 / n_surv)
    for _ in range(100):
        over = {m: v for m, v in w.items() if v > cap_eff + 1e-12}
        if not over:
            break
        excess = sum(v - cap_eff for v in over.values())
        for m in over:
            w[m] = cap_eff
        under = [m for m in w if m not in over]
        if not under:
            break
        under_total = sum(w[m] for m in under)
        for m in under:
            w[m] += excess * (w[m] / under_total if under_total > 0
                              else 1.0 / len(under))
    total_w = sum(w.values())
    w = {m: v / total_w for m, v in w.items()}
    for m in zeroed:
        w[m] = 0.0
    return w


def compute_performance_scores_detailed(metrics, naive_key=NAIVE_KEY):
    """{model: {score, skill, known}} for every non-baseline model.

    skill = 1 - error_model / error_naive (log_rmse preferred, else
    rmse_pct — one field for both), score = clip(50 + 250*skill, 5, 100):
    matching Naive scores 50, 20% better scores 100, 20% worse floors at
    the clip. Unknown (no valid folds, or Naive reference unavailable) ->
    score 50.0 neutral with skill NaN and known=False, so callers can
    distinguish 'measured average' from 'not measured' instead of treating
    a fabricated default as data. Baselines (Naive, Drift RW) are excluded:
    they are references, not scored candidates."""
    candidates = [m for m in metrics if m not in BASELINE_KEYS]
    field, errors = _error_metric(metrics, candidates)
    naive_err = metrics.get(naive_key, {}).get(field)
    naive_ok = (naive_err is not None and np.isfinite(naive_err)
                and naive_err > 0
                and metrics.get(naive_key, {}).get("n_folds_used", 1) > 0)
    out = {}
    for m in candidates:
        if naive_ok and m in errors:
            skill = 1.0 - errors[m] / float(naive_err)
            out[m] = dict(score=round(float(np.clip(50.0 + 250.0 * skill, 5.0, 100.0)), 2),
                          skill=float(skill), known=True)
        else:
            out[m] = dict(score=50.0, skill=float("nan"), known=False)
    return out


def compute_performance_scores(metrics, naive_key=NAIVE_KEY):
    """Out-of-sample Performance_i (5-100) from walk-forward metrics — the
    ONLY valid source for Performance_i in
    Score_i = alpha*Performance_i + beta*Suitability_i. Never in-sample fit.
    See compute_performance_scores_detailed for the formula; unknown models
    score a neutral 50.0 (use the detailed version's `known` flag to tell
    measured from unmeasured)."""
    return {m: v["score"]
            for m, v in compute_performance_scores_detailed(metrics, naive_key).items()}


# ─────────────────────────────────────────────
# LEAKAGE-SAFE ENSEMBLE OOS EVALUATION
# ─────────────────────────────────────────────
def ensemble_oos_evaluation(fold_records, burn_in=8):
    """Score ensemble strategies genuinely out-of-sample from fold records.

    For each outer fold f (the burn_in-th fold onward, 0-based fold index
    >= burn_in), ensemble weights are computed ONLY from folds < f via
    compute_backtest_weights(metrics_from_fold_records(prior records)) —
    no information from fold f or later can influence fold f's weights, so
    the comparison is leakage-safe by construction. The first burn_in
    folds are the weight-estimation burn-in and are not scored.

    Strategies: "Weighted Ensemble" (above weights), "Equal Ensemble"
    (equal over candidate models available that fold), "Naive", "Drift RW".
    Ensemble terminal quantiles are the weighted average of model quantiles
    (Vincentization — quantile averaging, not a mixture distribution; it
    typically yields narrower intervals than a mixture). Mean/median are
    weighted the same way. CRPS for ensembles is the quantile-grid pinball
    approximation (no retained joint samples), labelled as such.

    Returns dict(burn_in, n_outer_folds, strategies={name: metrics},
    outer_fold_records=[one record per (outer fold, strategy), including
    the weights used], note)."""
    note = ("Weights for outer fold f use only folds < f (burn-in folds are "
            "unscored); ensemble quantiles are weighted averages of model "
            "quantiles (Vincentization, narrower than a mixture); CRPS for "
            "every strategy here is the quantile-grid pinball approximation "
            "(comparable across strategies, tail-truncated).")
    records = list(fold_records)
    folds = sorted({r["fold"] for r in records})
    outer_folds = [f for i, f in enumerate(folds) if i >= burn_in]
    if not outer_folds:
        return dict(burn_in=burn_in, n_outer_folds=0, strategies={},
                    outer_fold_records=[],
                    note=note + f" Not enough folds: have {len(folds)}, "
                                f"need > burn_in={burn_in}.")

    by_fold_model = {(r["fold"], r["model"]): r for r in records}
    candidate_models = []
    for r in records:
        if r["model"] not in BASELINE_KEYS and r["model"] not in candidate_models:
            candidate_models.append(r["model"])

    outer_records = []
    for f in outer_folds:
        prior = [r for r in records if r["fold"] < f]
        prior_metrics = metrics_from_fold_records(prior)
        bt_weights = compute_backtest_weights(prior_metrics) or {}

        # Models usable on this fold: genuine success with finite quantiles.
        available = {}
        for m in candidate_models:
            rec = by_fold_model.get((f, m))
            if rec is not None and not rec["failed"] and np.isfinite(rec.get("median_terminal", np.nan)):
                available[m] = rec
        ref = next(iter(available.values()), None) or by_fold_model.get((f, NAIVE_KEY))
        if ref is None:
            continue
        S0, actual_terminal = ref["S0"], ref["actual_terminal"]

        def _blend(weights):
            """Weighted-average quantiles/mean/prob_loss over available models."""
            usable = {m: w for m, w in weights.items()
                      if m in available and w > 0}
            if not usable:
                return None, None, np.nan, {}
            tw = sum(usable.values())
            usable = {m: w / tw for m, w in usable.items()}
            quantiles = {}
            for q, key in _Q_KEYS:
                field = "median_terminal" if key == "median" else key
                vals = [(usable[m], available[m][field]) for m in usable
                        if np.isfinite(available[m].get(field, np.nan))]
                if vals:
                    quantiles[q] = float(sum(w * v for w, v in vals)
                                         / sum(w for w, _ in vals))
            mean_terminal = float(sum(usable[m] * available[m]["mean_terminal"]
                                      for m in usable))
            prob_loss = float(sum(usable[m] * available[m]["prob_loss"]
                                  for m in usable
                                  if np.isfinite(available[m].get("prob_loss", np.nan))))
            return quantiles, mean_terminal, prob_loss, usable

        strategies_here = {}
        q, mean_t, pl, w_used = _blend(bt_weights)
        strategies_here["Weighted Ensemble"] = (q, mean_t, pl, w_used, True)
        q, mean_t, pl, w_used = _blend({m: 1.0 for m in available})
        strategies_here["Equal Ensemble"] = (q, mean_t, pl, w_used, True)
        for key in BASELINE_KEYS:
            rec = by_fold_model.get((f, key))
            if rec is not None and not rec["failed"]:
                quantiles = {q_: rec["median_terminal" if k == "median" else k]
                             for q_, k in _Q_KEYS
                             if np.isfinite(rec.get("median_terminal" if k == "median" else k, np.nan))}
                strategies_here[key] = (quantiles, rec["mean_terminal"],
                                        rec.get("prob_loss", np.nan),
                                        {key: 1.0}, key != NAIVE_KEY)

        for name, (quantiles, mean_t, pl, w_used, directional) in strategies_here.items():
            rec = _blank_record(name, f, ref["cutoff_date"], ref["test_end_date"],
                                S0, ref.get("seed", 42), ref.get("horizon", 0))
            rec["actual_terminal"] = actual_terminal
            rec["weights"] = w_used
            rec["strategy"] = name
            if quantiles and mean_t is not None and np.isfinite(mean_t):
                rec.update(_score_terminal(S0, actual_terminal, mean_t, quantiles,
                                           prob_loss=pl, samples=None,
                                           directional=directional))
                rec["failed"] = False
                rec["status"] = "OK"
                rec["model_actual"] = name
            else:
                rec["failed"] = True
                rec["error"] = "no candidate model available / no weights"
                rec["status"] = "FAILED"
            outer_records.append(rec)

    strategies = metrics_from_fold_records(outer_records) if outer_records else {}
    return dict(burn_in=burn_in, n_outer_folds=len(outer_folds),
                strategies=strategies, outer_fold_records=outer_records,
                note=note)
