# EGX30 Stochastic Forecaster — Market Intelligence & Stochastic Risk Platform

A Streamlit application for forecasting Egyptian Exchange (EGX30) stocks using
six stochastic models, with walk-forward backtesting driving a data-driven
ensemble and conformal-calibrated interval bands, plus historical analysis,
model diagnostics, risk metrics, and stress-testing.

## Pages

- **Forecast** — Monte Carlo price projection (up to 30 trading days) across
  GBM, GJR-GARCH (skew-t), Jump-Diffusion, ARIMA (AICc-selected order),
  Heston, and 2-state Regime-Switching, blended into an
  ensemble. Includes market-sentiment override, shock/stress scenarios, a
  seed control (same seed + inputs = identical forecast), a Risk tab
  (VaR/CVaR/drawdown/skew/kurtosis), and CSV + .txt summary + PDF report
  export (`report.py`) recording seed, path count, inputs, the exact data
  window, and — when a backtest for the same ticker is saved — a Backtest
  Evidence table. Saved backtest weights show their provenance (date, folds,
  horizon) on the page, with a warning if the forecast horizon differs from
  the backtest horizon. Model fallbacks (e.g. GARCH → GBM) are shown as
  visible warnings, never silently relabelled. Conformal calibration
  (Advanced Settings, on by default) corrects the interval bands from a
  saved backtest at the same ticker and horizon, shows the raw band as
  dashed lines next to the calibrated one, and is recorded in the .txt/PDF
  reports (status, folds, deltas, raw vs calibrated terminal interval,
  ensemble method).
- **Backtest** — expanding-window, out-of-sample, no-look-ahead validation of
  all six models plus Naive and Drift RW baselines (seeded, reproducible;
  defaults 25 folds × 10-day horizon × 1,000 paths — about a minute).
  Distributional scoring (coverage, pinball, CRPS, Diebold–Mariano vs Naive),
  an out-of-sample check of the ensemble itself, a conformal-calibration
  check (coverage 50/80/90 before vs after, calibration from past folds
  only), and inverse-MSE ensemble weights (shrunk toward equal, capped at
  40%, worse-than-naive zeroed); click "Use these weights in Forecast" to
  apply them — and the saved fold records used for calibration — to the
  same ticker.
- **Analysis** — pure historical price behaviour: moving averages, return
  distribution, rolling volatility. No forecasting models run here.
- **Diagnostics** — historical diagnostics, model suitability scores and
  roles, Heston/Jump-Diffusion calibration status, and detected historical
  stress episodes.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python: `.python-version` pins 3.12 — the version this codebase was tested
against on the audit VM. It has also been run on Python 3.14 on the
developer's laptop, but 3.12 is the pinned/reproducible target; if a pinned
dependency has no wheel for your Python, use 3.12 rather than loosening the
pins. `.streamlit/config.toml` sets `[server] headless = true` so the app
can run on a server/VM without trying to open a browser.

Then open the local address Streamlit prints (usually http://localhost:8501).

Requires internet access to Yahoo Finance (`query1/query2.finance.yahoo.com`)
for live price data — the app fails gracefully (with a clear on-screen
message, not a stack trace) if that's unreachable, but obviously won't have
anything to forecast.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

(`requirements-dev.txt` is `requirements.txt` plus pinned `pytest==9.2.0`.)

The test suite (`tests/`) is fully offline — all price series are synthetic
fixtures in `conftest.py`, so it runs in CI without network access. It covers
the 6-model engine, ensemble weighting, shock scenarios, backtest fold
generation/look-ahead guard, diagnostics/stress/caching/report modules, and
the Phase A correctness regressions (`tests/test_phase_a.py`), Phase B
distributional-backtest/report behaviour, and Phase C conformal calibration.

## Phase A correctness fixes (Dec 2026 audit)

- **One drift convention:** mu = E[log return]/day in every model. GBM/Jump/
  Heston previously subtracted an Itô −0.5σ² term that GARCH/ARIMA did not,
  creating a fake ~5–12%/yr spread between models.
- **Drift shrinkage:** the regime drift (which leans on a noisy 21-day mean)
  is shrunk toward 0 by estimation uncertainty (t²/(t²+4), effective
  n≈60); cap tightened to ±0.5σ/day; sentiment clipped to [−1, 1].
- **Fallback flags:** every result carries `model_actual`, `status`,
  `fallback_reason`. The ensemble excludes a fallback duplicate when the
  real model is present (weights renormalised, exclusion reported).
- **Seeded reproducibility:** Forecast and Backtest have seed controls
  (default 42); per-model/per-fold RNGs are spawned from SeedSequence;
  seed + paths + inputs are printed in the .txt/PDF reports.
- **Cache keys identify the computation:** series content hash (revised
  prices invalidate), run-config hash (models/weights/sentiment/inflation/
  thresholds), hashed suitability/performance, bounded `max_entries`.
  Forecast `params_key` includes the backtest-weights version and seed and
  excludes display-only toggles.
- **Jump-Diffusion:** diffusion variance is total variance minus the jump
  component (no double-counted tails); mu_j is the actual jump mean;
  assumed fallback parameters are flagged.
- **GARCH:** paths start from the last filtered conditional variance (not
  unconditional), mean fitted properly, convergence/persistence flagged
  instead of silently reset, simulation vectorised over paths.
- **Heston:** consistent daily units (kappa/day, daily variance, dt=1 day),
  parameter bounds, Feller-condition cap flagged in status.
- **Ensemble:** headline mu/sigma/prob_loss use the same weights as the
  quantile curves; negative scores clip to zero weight; gamma validated.
- **Labels:** "90% prediction interval (P5–P95)" (not CI); shock percentages
  show actual price impact exp(magnitude)−1; model roles based on
  placeholder performance are disclosed as provisional.

## Phase B evaluation fixes (Dec 2026 audit)

- **Real backtest size:** defaults are now 25 folds (was 5) × 10-day horizon
  × 1,000 Monte Carlo paths/fold, min training window 250 days, seed 42.
  The page states the runtime honestly (25 folds × 8 models incl. baselines
  × 1,000 paths = 200 model fits/simulations; Phase D ARIMA order
  selection + regime-switching fits make this minutes, not seconds), shows how many folds
  *actually* ran and the test-window date range, and warns when fewer than
  10 folds ran (wide uncertainty; DM p-values indicative only).
- **Distributional metrics:** each model is scored on its full predictive
  distribution, not just a point path — terminal log-RMSE (headline),
  RMSE/MAE/MAPE %, directional accuracy, interval coverage at 50/80/90%
  vs nominal (miscoverage flagged, not hidden), interval width, pinball
  loss (5/50/95), CRPS, and the Monte Carlo standard error so simulation
  noise isn't mistaken for skill. Fold records keep terminal
  actual/median/quantiles for inspection and CSV export.
- **Baselines + significance:** Naive persistence and Drift RW (random walk
  with drift) are always scored alongside. A Diebold–Mariano test vs Naive
  (statistic, p-value, fold count) separates "looks better" from
  "distinguishable from doing nothing".
- **Ensemble evaluated out-of-sample:** after an 8-fold burn-in, each outer
  fold's weights are learned from past folds only; Weighted vs Equal vs
  Naive vs Drift RW are compared on log-RMSE/coverage/CRPS/directional.
  The page states plainly when the weighted ensemble does *not* beat equal
  weighting or Naive.
- **Weights:** inverse-MSE on out-of-sample log error, shrunk toward equal
  weighting, capped at 40% per model, models worse than Naive zeroed.
  Performance scores are rescaled (50 + 250·skill vs Naive) instead of the
  old 0–100 clip that compressed real differences. Saved weights carry
  provenance (computed date, actual folds, horizon, seed, metrics,
  ensemble-OOS summary) into the Forecast page and PDF report.
- **Stress coherence:** stress scenarios are applied coherently across the
  simulated paths/horizon rather than as disconnected per-day widening, so
  stressed quantiles, drawdowns and loss probabilities describe one
  scenario instead of several inconsistent ones.
- **Suitability fixes:** suitability scoring/roles were corrected so scores
  reflect each stock's own historical behaviour consistently (and stay
  independent of the selected stress scenario); roles based on placeholder
  performance remain disclosed as provisional.
- **Report hardening:** PDF text is XML-escaped (ticker/name/regime/shock/
  model/risk rows), NaN/missing values print as "n/a" (never "nan"),
  missing weight-config keys no longer crash, non-finite or non-summing
  ensemble weights get a footnote instead of silent renormalisation, and
  the report records the data window plus optional Backtest Evidence.

## Phase C conformal calibration (Dec 2026 audit)

**The problem in plain words.** A band labelled "90% prediction interval
(P5–P95)" is a promise: the actual price should land inside it about 90% of
the time. Phase B measured that promise in the backtest and it often fails —
the bands are typically too narrow (overconfident), so a "90%" band might
only contain the outcome 70% of the time. A too-narrow band is worse than no
band, because it looks precise while being wrong.

**What conformal calibration does.** It measures the past misses and corrects
for them, nothing more mystical than that:

1. In the backtest, each fold produced a band and then reality happened. For
   every fold we can measure by how much (in log-price terms) the outcome
   missed the band, or how much spare room it had inside it.
2. From those past misses we compute one correction per band level
   (50% / 80% / 90%): a delta that says "widen by this much" (positive) or
   "you can shrink by this much" (negative). Recent folds count more than
   old ones (recency weighting, half-life 12 folds), because the market's
   recent behaviour is the better guide to next month than behaviour from
   years ago. At least 8 calibration folds are required — with fewer, the
   app refuses to fabricate a delta and says so.
3. On the Forecast page, the same delta is applied to the new forecast's
   bands. The raw (pre-calibration) 90% band stays visible as faint dashed
   lines, and the raw vs calibrated terminal interval is printed on the
   page and in the .txt/PDF reports, so the size of the correction is never
   hidden.

The default method is **interval-delta conformal**: one symmetric
widening/shrinking amount per band. Per-quantile shifts (moving each of
P5/P10/…/P95 by its own amount) exist as an option in `conformal.py` but are
not the default — with only a handful of calibration folds, estimating seven
separate shifts is noisier than estimating one delta per band, and on
synthetic tests it performed worse.

**How it is checked honestly.** The Backtest page does not just assert that
calibration helps; it tests it out-of-sample. For each outer fold (after an
8-fold burn-in), calibration uses only the folds before it, then raw vs
calibrated coverage/width/pinball are scored on that fold. The table shows
coverage50/80/90 before → after per model and ensemble strategy, the width
change (so "better coverage" cannot be bought silently with a much wider
band), and a plain verdict on whether coverage90 moved closer to or farther
from 90%. On a synthetic proof (17 outer folds), raw 90% coverage ranged
0.71–0.94 across models and calibrated coverage 0.82–0.94, with width90
growing ~45% — the raw bands really were far too narrow — while CRPS was
roughly unchanged. That is synthetic evidence the mechanism works, not a
promise about any real EGX stock.

**Pooled-path ensemble vs quantile averaging.** The live ensemble now pools
the models' simulated paths in proportion to their weights and takes
quantiles of the pooled paths (`ensemble_method = "pooled_mixture"`, shown
on the page and in reports). Pooling preserves between-model disagreement:
if GBM says 100 and Heston says 120, the pooled band is wide, as it should
be. The older method, Vincentization, averages the models' quantiles
(average of the P5s, average of the P95s, …), which typically produces a
narrower band than the mixture actually implies; it remains only as a
fallback (`"vincentization_fallback"`) when pooled paths are unavailable,
and the page says which one was used. Note the backtest's ensemble fold
records are still Vincentized (they are built from stored fold quantiles,
not paths), so ensemble calibration deltas transfer to the live pooled
ensemble only approximately — stated on both pages.

**How to use it.**

1. On the Backtest page, run a backtest for the ticker at the horizon you
   intend to forecast (e.g. 15 days), with as many folds as history allows.
2. Click **"Use these weights in Forecast"**. This saves the weights *and*
   the fold records (per-model folds plus Weighted Ensemble outer folds).
3. On the Forecast page, pick the same ticker and the same horizon, leave
   **"Conformal calibration (honest intervals)"** on (Advanced Settings,
   on by default), and run. Per-model bands are calibrated from their own
   folds; the ensemble band is calibrated from the Weighted Ensemble outer
   records when at least 8 exist, otherwise the ensemble band stays raw and
   the page says exactly that. If the ticker or horizon does not match the
   saved backtest, calibration is not applied and the page tells you to run
   the Backtest at that horizon — it never auto-runs a backtest for you,
   and it never borrows calibration from a different horizon.

**Limitations (say these out loud).**

- **No guarantee.** The textbook conformal coverage guarantee needs
  *exchangeability* — future folds statistically interchangeable with past
  ones. Markets violate that under regime change (a devaluation, a crash, a
  policy shift), so this is an empirical correction measured on recent
  history, not a promise that the next 90% band covers with 90%
  probability.
- **Small calibration n.** Even 25 folds is a small sample: one fold more
  or less inside the band moves coverage in coarse steps, deltas are
  estimates with wide uncertainty, and the before/after table inherits that
  noise. More folds help; nothing makes 25 folds into 2,500.
- **Earlier days are an approximation.** Calibration is measured at the
  terminal horizon (day H). For day t < H the delta is scaled by √(t/H)
  (diffusion scaling — uncertainty grows roughly with √t), which is
  reasonable but not measured directly.
- **Ensemble transfer is approximate**, for the Vincentized-records vs
  pooled-live-ensemble reason above.
- Calibration fixes band *width/location honesty*; it does not make the
  point forecast, the drift, or the descriptive label any more accurate.


## Phase D model upgrades (Dec 2026 audit)

Each upgrade was kept or rejected on synthetic data with known truth
(25 folds × 10 days × 1,000 paths; full numbers in the audit evaluation
file, synthetic — not EGX live performance):

- **GJR-GARCH(1,1,1) with skew-Student-t innovations** (internal key stays
  "GARCH" so saved weights/calibration still line up; display label
  "GJR-GARCH (skew-t)"). Plain words: bad news raises tomorrow's
  volatility more than good news of the same size (the gamma asymmetry
  term), and the shock distribution has fat, skewed tails instead of
  Normal thin tails. On a synthetic GJR-skewt series it improved
  log-RMSE 0.0610 → 0.0591 and CRPS 0.0299 → 0.0295 vs the old
  GARCH-Normal, and also improved on the Phase B/C continuity series —
  **kept**. Fallback chain GJR-skewt → GARCH-Normal → GBM, every step
  flagged.
- **ARIMA order selection by AICc** over {(0,0,0), (1,0,0), (0,0,1),
  (1,0,1), (2,0,1), (1,0,2)} with residual-bootstrap innovations
  (preserves fat tails) and initial state from fitted residuals,
  instead of fixed ARIMA(1,0,1) Normal. Matched or improved on two of
  three synthetic series, slightly worse point error on the third
  (within fold noise, n=25) — **kept**. Selected order + AICc are shown
  in the model status.
- **Regime-Switching (new 6th model):** Hamilton 2-state Markov model —
  the market is in a calm or a turbulent hidden state and switches with
  estimated probabilities; paths start from today's filtered state
  probabilities. On a synthetic regime-switching series it had the best
  CRPS of all models (0.0192 vs Drift RW 0.0221) and improved the
  out-of-sample ensemble; on the continuity series the ensemble was
  ~1% worse in log-RMSE (within noise, 17 outer folds) — **kept**, with
  regime drift deviations shrunk 75% toward the shared drift and
  weak-separation/short-sample fallbacks flagged, never silent.
- **EWMA volatility blend for GBM/Jump-Diffusion: rejected.** It improved
  CRPS on two synthetic series but dropped 90% coverage on the
  continuity series (GBM 0.84 → 0.76, Jump 0.80 → 0.76), so the default
  is off (`USE_EWMA_VOL_BLEND = False` in common.py).
- **Heston unchanged** (documented weakest model; no QE scheme this
  phase).
- **Runtime:** backtests are slower — ARIMA fits 6 candidate orders and
  regime-switching fits per fold. Synthetic 25-fold × 1,000-path
  backtest: ~7–9s before Phase D, ~50–65s after. The Backtest page
  states minutes, not seconds, at defaults.

## Phase E data trust, calendar and honest labels (Dec 2026 audit)

**Data trust.** Every page now asks `get_working_tickers_status()` which
EGX30 tickers Yahoo actually returned data for. If none could be verified
(feed down), the page says so plainly and offers a manual ticker input
(e.g. `COMI.CA`) instead of presenting the full EGX30 list as if it were
working or crashing on an empty selector. Loads go through
`load_data_with_metadata(...)` — `live=True` only on the Forecast page
(end capped at today in Cairo), `live=False` (historical, end date as
requested) on Backtest/Analysis/Diagnostics — and each page renders the
data banner after loading: source (Yahoo Finance adjusted close), window,
observation count, zero-return and zero-volume day shares, a hard warning
if the last close is stale (more than 3 EGX trading days old on a live
load), flagged jump days (kept, not deleted), and the survivorship /
price-limit caveats below. Timestamps are Cairo time and labelled
"Cairo", wherever the app happens to run.

**EGX holiday calendar — maintenance.** `egx_calendar.py` knows the
Sun–Thu trading week plus EGX closure holidays for 2024–2027, and
`egx_bdate_range(start, periods)` returns trading days *strictly after*
`start` (so the Forecast page passes the last close date itself).
**Verify the table against the official EGX holiday announcement every
year** before relying on it live: observed-Thursday shifts of fixed-date
holidays are announced year by year, and lunar (Hijri) feasts — Eid
al-Fitr, Eid al-Adha/Arafat, Islamic New Year, Prophet's Birthday — depend
on moon sighting, so their dates in the table are estimated (marked
"(estimated)") until announced. Outside 2024–2027 only the Sun–Thu
weekend rule applies, and the data banner warns when a price window
extends beyond calendar coverage.

**Trading days per year: 242, not 252.** EGX trades Sun–Thu with Egyptian
holidays; COMI's Yahoo rows per year 2020–2025 were 243, 244, 244, 242,
240, 242 (mean 242.2). All annualisation in the app now uses
`TRADING_DAYS_YEAR = 242` (annualised volatility, model-implied Sharpe,
rolling volatility, and the daily inflation/risk-free conversions);
252-day *lookback windows* are unchanged. Effect vs the old 252:
annualised volatility and Sharpe scale by √(242/252) ≈ 0.98, i.e. they
read about **2% lower** than before for the same daily numbers — that is
the correction working, not a change in the stock.

**Honest labels.** Trading-action wording is gone everywhere (pages,
.txt/PDF reports, this README). The forecast label is descriptive only
("Model mean above last close", "Simulated paths mostly end below last
close", …) with its horizon-scaled thresholds printed next to it;
"Ensemble mean (simulated)" replaces target-price wording, and path
shares are "Share of paths ending above / below last close". Every hero
subtitle states: statistical / stochastic models — not financial advice.
Historical risk is labelled with its definition and window, e.g.
"Historical 1-day VaR 95% (5th percentile of daily log returns,
<start>–<end>)", shown as a positive loss magnitude with the meaning
"losses were worse than this on about 5% of days" — it is not a maximum
loss. CVaR 95% (daily) is the average loss on the worst ~5% of days.
Inflation and risk-free inputs carry the note "default value, undated —
edit to current CBE/CAPMAS figures"; no current macro figure is baked in
as if it were live.

**Data limitations (say these out loud).**

- **Yahoo adjusted close:** prices are Yahoo Finance's split/dividend
  adjusted closes, not official EGX prints; adjustment factors, missing
  bars and vendor errors flow straight into calibration.
- **Survivorship:** the universe is *current* EGX30 constituents.
  Delisted or demoted names are absent, so history is biased toward
  survivors and cannot represent the index as it was.
- **Price limits / halts:** EGX daily price limits and trading halts
  censor observed returns — a limit-locked day understates the move that
  "wanted" to happen, which understates volatility and tail risk.
- **Zero-volume / zero-return rows:** illiquid names can print unchanged
  closes on zero volume. Those rows are kept (deleting them would invent
  a different history) but the banner reports their share; a high share
  means the "daily" returns are partly stale marks, and every model
  downstream inherits that.
- The holiday calendar is only as good as its yearly verification (see
  above); estimated lunar dates can be off by a day.

## Design notes / known limitations

- **Regime detection** (`common.detect_regime`) is a heuristic threshold
  classifier on weighted 21/63/252-day returns — not a statistically fitted
  regime model. (The separate Regime-Switching model IS a fitted
  2-state Markov model; the heuristic label still drives the shared
  drift.) All six models still share one calibrated drift; they differ
  in volatility/tail/regime dynamics.
- **Conformal calibration is empirical, not a guarantee:** Phase C
  calibrates bands from past backtest folds (same ticker, same horizon,
  ≥8 folds) and checks the correction out-of-sample, but exchangeability
  fails under regime change, calibration n is small (25 folds at best),
  earlier-day scaling √(t/H) is an approximation, and ensemble deltas come
  from Vincentized fold records while the live ensemble pools paths. A
  nominal 90% interval still need not cover 90% of future outcomes. Even
  at 25 folds, metric differences are noisy and DM tests are indicative;
  weights/roles remain indicative, and weights/calibration measured at one
  horizon do not transfer to another (the Forecast page warns on horizon
  mismatch and refuses to calibrate across horizons).
- **Descriptive labels only (Phase E):** the forecast label (e.g. "Model
  mean above last close") is a threshold description of the ensemble's own
  simulated return and share of paths below the last close, with the
  thresholds printed next to it. It is not a backtested trading rule, has
  no demonstrated out-of-sample profitability, and is not financial advice.
- **Jump-diffusion** detection is a threshold split (2.5σ legacy / MAD-based
  calibrated), not an MLE/EM decomposition.
- **GJR-GARCH** skew-t parameters are estimated per ticker/fold and can
  be unstable on short samples (eta hitting bounds); the fallback chain
  GJR-skewt → GARCH-Normal → GBM is flagged in status when it triggers.
- **Regime-Switching** estimation is unstable on small samples (needs
  ≥250 returns, weak-separation flagged); regime drift deviations are
  shrunk 75% toward the shared drift because raw regime means are noisy.
  Heston parameters are historically estimated heuristics, not
  option-implied calibration (EGX has no liquid options to calibrate to).
- **Stress scenarios** are hypothetical "what if" analyses and are still
  not backtested (there is nothing historical to validate a chosen shock
  against); per-model role scaling remains a simplification.
- **Sharpe ratio** on the Forecast page is model-implied (derived from the
  simulation's own drift/vol assumptions), not backtested — labelled as such.
- Data is Yahoo Finance adjusted close for current EGX30 constituents
  (survivorship bias; EGX holiday calendar covers 2024–2027, see Phase E;
  illiquid/stale prints and zero-volume/zero-return rows are warned about
  in the data banner but not silently filtered).

## Project structure

```
app.py                      Home page (links all 4 pages)
common.py                   Styling, data loading/validation, 6-model engine,
                             ensemble blending, fallback/status reporting
egx_calendar.py             EGX Sun–Thu + holiday calendar (2024–2027),
                             TRADING_DAYS_YEAR = 242
metrics.py                  Descriptive labels, historical VaR/CVaR, Cairo time
backtest.py                 Walk-forward backtest engine + ensemble weighting
conformal.py                Phase C conformal calibration (interval-delta
                             default) + leakage-safe out-of-sample evaluation
diagnostics.py              Historical diagnostics, suitability/roles,
                             Heston & Jump calibration, stress episodes
stress_engine.py            Stress scenario parameters + stressed simulation
caching.py                  Streamlit cache layers (content/config-hashed keys)
report.py                   PDF report generation (Forecast page export)
pages/1_📈_Forecast.py       Monte Carlo forecast page
pages/2_📊_Analysis.py       Historical analysis page
pages/3_🧪_Backtest.py       Walk-forward backtest page
pages/4_🔬_Diagnostics.py    Diagnostics / suitability / calibration page
.streamlit/config.toml      Theme (keep in sync with CSS tokens in common.py)
tests/                      Offline pytest suite (incl. test_phase_a.py)
requirements.txt            Pinned dependencies
requirements-dev.txt        requirements.txt + pinned pytest (tests)
.python-version             Pinned Python 3.12 (also run on 3.14 laptop)
```

## Disclaimer

Educational use only. Forecasts are probabilistic outputs from statistical
models fitted to historical price data. They do not constitute financial
advice. Consult a licensed financial advisor before investing.
