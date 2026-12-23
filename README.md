# EGX30 Stochastic Forecaster

**Calibrated price ranges for Egyptian Exchange stocks — and a rigorous test of what such models can and cannot predict.**
Statistical / stochastic models, not financial advice. No buy/sell recommendations are made or implied anywhere in this project.

**Author:** Osman O. Hegazy
**Live demo:** https://egx30-stochastic-forecaster.streamlit.app/
**Full results:** [RESULTS.md](RESULTS.md) · **Per-fold data:** [`results/`](results/)

## What this is, and why

Most student "stock prediction" projects report a single accuracy number on a
single train/test split. This project asks the harder question: over many
out-of-sample folds, across COVID, the 2022–2023 Egyptian pound devaluations,
the 2024 float and 2025–2026, do six stochastic models produce *honest
uncertainty ranges* for EGX stocks — and can any of them beat the trivial
baseline "the price stays where it is"?

The answer, measured rather than asserted: the ranges are close to honest
(83–92% empirical coverage for nominal 90% intervals, pooled by model), and
no model demonstrably beats the naive baseline on point forecasts. The system
is therefore presented as a calibrated risk-range tool, not a price predictor.

## Key results (223 walk-forward folds)

Protocol: COMI, TMGH (81 folds each) and FWRY (61 folds); 10-trading-day
horizon; 1,000 Monte Carlo paths per fold; seed 42; expanding training
window (minimum 500 days); folds stepped every 21 trading days; test windows
2019-12 → 2026-11. Zero fold failures and zero silent model fallbacks in
1,784 model-fold runs. Numbers below were recounted from the per-fold CSVs in
[`results/`](results/).

| Model | Coverage90 (pooled) | log-RMSE ↓ | CRPS ↓ |
|---|---|---|---|
| GBM | 200/223 = 90% | 0.0763 | 0.0428 |
| GJR-GARCH (skew-t) | 190/223 = 85% | 0.0768 | 0.0419 |
| Jump-Diffusion | 196/223 = 88% | 0.0769 | 0.0430 |
| ARIMA (AICc order, residual bootstrap) | 205/223 = 92% | 0.0778 | 0.0427 |
| Heston | 184/223 = 83% | 0.0760 | 0.0422 |
| Regime-Switching (2-state Hamilton) | 194/223 = 87% | 0.0764 | 0.0421 |
| Naive ("price stays") | 1/223 ≈ 0% (no interval) | 0.0771 | 0.0571 |
| Drift random walk | 195/223 = 87% | 0.0772 | 0.0437 |

- **No point-forecast edge.** No model or ensemble beat Naive significantly
  on 10-day log-RMSE in any ticker/period cell (Diebold–Mariano; smallest
  p = 0.063 anywhere, and that model was *worse* than Naive). Directional
  hit rates sit near a coin flip.
- **Ranges carry the value.** Every model's CRPS (≈0.042) is far better than
  Naive's no-uncertainty point (0.057): the distributional forecast is
  informative even though the point forecast is not.
- **Weak spot found, not hidden.** COMI coverage in 2022–2023 was only
  74–83% across models (n = 23 folds) — bands were too narrow through the
  devaluations. 2024 coverage was 83–92%.
- **Conformal calibration = crisis insurance.** Recency-weighted conformal
  correction (calibration from past folds only) restored COMI/FWRY coverage
  to ≈90–96% at +19% to +69% wider bands and slightly worse CRPS; on TMGH,
  where raw bands already covered well, it sometimes shrank bands and hurt.
  It protects coverage when regimes break, at a stated premium — it does not
  improve the point forecast, and no coverage guarantee is claimed
  (exchangeability does not hold for financial time series).
- **Weighted ≈ equal ensemble.** Inverse-MSE weights (shrunk to equal,
  capped, worse-than-naive zeroed), evaluated genuinely out-of-sample,
  matched equal weighting to the 3rd–4th decimal.

![Pooled 90% interval coverage by model](assets/coverage_by_model.svg)

![Interval coverage by regime](assets/coverage_by_period.svg)

## Methods

Six models share one drift convention (expected daily log return, shrunk
toward zero by signal strength) so cross-model differences are real, not
definitional: GBM; GJR-GARCH(1,1,1) with skew-t innovations (asymmetry +
fat tails; flagged fallback chain to GARCH-Normal, then GBM); Merton
jump-diffusion (jump variance not double-counted); ARIMA with AICc order
selection over six orders + residual bootstrap; Heston stochastic volatility
(heuristic calibration — EGX has no liquid options market to calibrate
against, and it is the weakest-covering model, as the table shows);
2-state Hamilton regime-switching with regime drift deviations shrunk 75%
toward the shared drift. The ensemble pools simulated paths in proportion to
weights rather than averaging quantiles.

Supporting pieces: EGX trading calendar (Sun–Thu week + 2024–2027 holiday
list, lunar dates flagged estimated), 242 trading days/year measured from
COMI history, data-quality banner on every page (source, window, last
trading day, stale-price share, hard warning if data is >3 EGX trading days
old), stress scenarios, historical VaR/CVaR with correct labelling, and
descriptive output labels with shown thresholds instead of trading signals.

## Evaluation design (leakage controls)

- Expanding-window walk-forward; training ends strictly before each test
  window; historical data loads are end-inclusive and cannot ingest future
  prices.
- Ensemble weights and conformal calibration use **past folds only**
  (nested evaluation, 8-fold burn-in) — the ensemble is scored
  out-of-sample, not on the folds that set its weights.
- Distributional scoring: coverage at 50/80/90%, interval width, pinball
  loss, CRPS, plus Diebold–Mariano tests against Naive.
- Model failures are imputed and counted, never silently dropped; fallbacks
  are flagged in the UI and excluded from the ensemble so a fallback is
  never double-counted under two names.
- Seeded throughout (default seed 42, common random numbers across models):
  same inputs + seed = identical output.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 (keep the terminal open; Ctrl+C to stop).
Python 3.12 is the pinned/tested version (`.python-version`); dependencies
are exact-pinned in `requirements.txt`. Live prices come from Yahoo Finance,
so an internet connection is required; if Yahoo is unreachable the app says
so plainly and offers manual ticker entry instead of crashing.

Suggested flow: **Backtest** page first (≈1 minute at defaults) → check
coverage / conformal / ensemble out-of-sample results → "Use these weights
in Forecast" → **Forecast** with the same ticker and horizon, conformal
calibration on. Analysis and Diagnostics pages cover historical behaviour,
model-suitability diagnostics and stress episodes.

## Reproducibility

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q        # 263 tests, offline, synthetic fixtures
python scripts/make_figures.py    # regenerate the figures above from results/
```

## Limitations (read before citing any number)

- **Data:** Yahoo Finance adjusted close, not exchange-official tape.
  Adjustment factors embed later corporate-action knowledge, and only three
  currently-liquid survivors (COMI, TMGH, FWRY) were validated — nothing is
  claimed for delisted or illiquid EGX names (survivorship/selection bias).
- **Scope:** 10-day horizon headline results; other horizons and the other
  EGX30 constituents are unvalidated and likely worse for thin names.
- **Dependence:** expanding training windows overlap between folds, so folds
  are not independent; Diebold–Mariano p-values and coverage errors are
  optimistic. Per-period cells have n = 12–23 folds (one fold ≈ 4–8 coverage
  points); FWRY's 2020–2021 cell is n = 4 and anecdotal.
- **No trading claim:** no transaction costs, slippage, price limits,
  position sizing or portfolio backtest. This is not a trading system and
  has no demonstrated edge after costs.
- **Known weak components:** Heston calibration is heuristic (no EGX options
  to calibrate to); EGX lunar-holiday dates are estimated and must be
  verified yearly against the exchange announcement; macro defaults
  (inflation/risk-free) are undated placeholders the user must update.

## Data sources

Yahoo Finance adjusted-close daily prices (`.CA` EGX symbols), retrieved
December 2026 for the validation study; live app data fetched at runtime.
EGX holiday dates compiled from published EGX trading-calendar listings
(sources cited in `egx_calendar.py`).

## Licence

MIT — see [LICENSE](LICENSE).
