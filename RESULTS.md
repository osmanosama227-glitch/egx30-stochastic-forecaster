# Results — multi-year / multi-regime validation (December 2026)

Question: does the verdict *"it gives a plausible range, not where the price
will be"* survive test folds spread across COVID, the 2022-2023
devaluations, the 2024 float/inflation period and 2025-2026?

Short answer: mostly yes for the range, still no for the point forecast.
This is a validation report, not trading advice.

## Protocol

- Tickers: COMI.CA, TMGH.CA (Yahoo adjusted close 2018-01-01 to 2026-12-22,
  2,208/2,207 rows), FWRY.CA (2019-08-14 to 2026-12-22, 1,788 rows).
- Horizon 10 trading days, 1,000 Monte Carlo paths/fold, seed 42, expanding
  training window, minimum 500 training days, folds stepped every 21 trading
  days (non-overlapping 10-day test windows). Training ends strictly before
  each test window.
- Folds: COMI 81 (test ends 2019-12-19 to 2026-11-26), TMGH 81, FWRY 61
  (from 2021-09-14; its 2020-2021 cell is n=4, anecdotal). Total 223.
- All 6 models + Naive + Drift RW baselines, scored with the app's own
  functions. Ensemble out-of-sample: weights from past folds only, burn-in 8.
  Conformal out-of-sample: calibration from past folds only, burn-in 8,
  recency half-life 12 folds.
- Zero fold failures and zero fallbacks in 1,784 model-fold runs; the GARCH
  slot ran as GJR-GARCH (skew-t) throughout.
- Per-fold records: `results/folds_<ticker>.csv`; aggregates:
  `results/summary.csv`. Headline numbers in README.md were recounted from
  the per-fold CSVs.


## COMI.CA overall (n=81 folds)

| Model | log-RMSE | Coverage90 | CRPS | Directional | DM p vs Naive |
|---|---|---|---|---|---|
| GBM | 0.0698 | 0.88 (71/81) | 0.0385 | 0.49 | 0.704 |
| GARCH | 0.0702 | 0.81 (66/81) | 0.0370 | 0.47 | 0.316 |
| Jump-Diffusion | 0.0698 | 0.84 (68/81) | 0.0386 | 0.47 | 0.611 |
| ARIMA | 0.0713 | 0.89 (72/81) | 0.0382 | 0.44 | 0.231 |
| Heston | 0.0699 | 0.77 (62/81) | 0.0378 | 0.49 | 0.639 |
| Regime-Switching | 0.0695 | 0.85 (69/81) | 0.0370 | 0.51 | 0.940 |
| Naive | 0.0694 | 0.00 (0/81) | 0.0493 | n/a | n/a |
| Drift RW | 0.0712 | 0.84 (68/81) | 0.0395 | 0.51 | 0.325 |

## TMGH.CA overall (n=81 folds)

| Model | log-RMSE | Coverage90 | CRPS | Directional | DM p vs Naive |
|---|---|---|---|---|---|
| GBM | 0.0728 | 0.91 (74/81) | 0.0417 | 0.55 | 0.317 |
| GARCH | 0.0736 | 0.88 (71/81) | 0.0408 | 0.54 | 0.451 |
| Jump-Diffusion | 0.0738 | 0.90 (73/81) | 0.0420 | 0.53 | 0.516 |
| ARIMA | 0.0751 | 0.95 (77/81) | 0.0416 | 0.45 | 0.898 |
| Heston | 0.0722 | 0.86 (70/81) | 0.0410 | 0.50 | 0.252 |
| Regime-Switching | 0.0736 | 0.88 (71/81) | 0.0413 | 0.51 | 0.330 |
| Naive | 0.0753 | 0.01 (1/81) | 0.0561 | n/a | n/a |
| Drift RW | 0.0728 | 0.90 (73/81) | 0.0423 | 0.50 | 0.574 |

## FWRY.CA overall (n=61 folds)

| Model | log-RMSE | Coverage90 | CRPS | Directional | DM p vs Naive |
|---|---|---|---|---|---|
| GBM | 0.0884 | 0.90 (55/61) | 0.0502 | 0.39 | 0.862 |
| GARCH | 0.0883 | 0.87 (53/61) | 0.0499 | 0.54 | 0.903 |
| Jump-Diffusion | 0.0889 | 0.90 (55/61) | 0.0504 | 0.44 | 0.562 |
| ARIMA | 0.0888 | 0.92 (56/61) | 0.0503 | 0.56 | 0.632 |
| Heston | 0.0878 | 0.85 (52/61) | 0.0498 | 0.51 | 0.785 |
| Regime-Switching | 0.0880 | 0.89 (54/61) | 0.0501 | 0.43 | 0.792 |
| Naive | 0.0882 | 0.00 (0/61) | 0.0689 | n/a | n/a |
| Drift RW | 0.0897 | 0.89 (54/61) | 0.0509 | 0.39 | 0.570 |

## Ensemble out-of-sample (weights from past folds only)

| Ticker | Strategy | Outer n | log-RMSE | Coverage90 | CRPS |
|---|---|---|---|---|---|
| COMI.CA | Weighted Ensemble | 73 | 0.0699 | 0.88 | 0.0355 |
| COMI.CA | Equal Ensemble | 73 | 0.0699 | 0.88 | 0.0355 |
| COMI.CA | Naive | 73 | 0.0695 | 0.00 | 0.0447 |
| COMI.CA | Drift RW | 73 | 0.0708 | 0.85 | 0.0371 |
| TMGH.CA | Weighted Ensemble | 73 | 0.0737 | 0.89 | 0.0390 |
| TMGH.CA | Equal Ensemble | 73 | 0.0738 | 0.90 | 0.0390 |
| TMGH.CA | Naive | 73 | 0.0757 | 0.01 | 0.0514 |
| TMGH.CA | Drift RW | 73 | 0.0732 | 0.90 | 0.0404 |
| FWRY.CA | Weighted Ensemble | 53 | 0.0877 | 0.89 | 0.0466 |
| FWRY.CA | Equal Ensemble | 53 | 0.0878 | 0.89 | 0.0467 |
| FWRY.CA | Naive | 53 | 0.0875 | 0.00 | 0.0602 |
| FWRY.CA | Drift RW | 53 | 0.0895 | 0.89 | 0.0480 |

Weighted and equal ensembles differ only in the 3rd-4th decimal everywhere;
neither beats Naive significantly on point error.

## Conformal calibration out-of-sample (calibration from past folds only)

Selected rows (full table in the analysis notes; deltas applied in log space,
recency half-life 12 folds, finite-sample correction, refused below 8
calibration folds):

| Ticker | Model | Outer n | Coverage90 before -> after | Width change | CRPS before -> after |
|---|---|---|---|---|---|
| COMI.CA | GBM | 73 | 0.88 -> 0.92 | +64% | 0.0363 -> 0.0370 |
| COMI.CA | GARCH | 73 | 0.81 -> 0.95 | +41% | 0.0352 -> 0.0355 |
| COMI.CA | Heston | 73 | 0.77 -> 0.92 | +54% | 0.0357 -> 0.0359 |
| COMI.CA | Weighted Ensemble | 72 | 0.88 -> 0.90 | +56% | 0.0359 -> 0.0365 |
| TMGH.CA | GBM | 73 | 0.92 -> 0.90 | +10% | 0.0399 -> 0.0403 |
| TMGH.CA | GARCH | 73 | 0.88 -> 0.90 | +11% | 0.0389 -> 0.0391 |
| TMGH.CA | Heston | 73 | 0.86 -> 0.88 | +18% | 0.0393 -> 0.0397 |
| TMGH.CA | Weighted Ensemble | 72 | 0.89 -> 0.89 | +13% | 0.0392 -> 0.0396 |
| FWRY.CA | GBM | 53 | 0.91 -> 0.94 | +34% | 0.0471 -> 0.0477 |
| FWRY.CA | GARCH | 53 | 0.87 -> 0.94 | +39% | 0.0469 -> 0.0476 |
| FWRY.CA | Heston | 53 | 0.85 -> 0.96 | +51% | 0.0465 -> 0.0472 |
| FWRY.CA | Weighted Ensemble | 52 | 0.88 -> 0.94 | +31% | 0.0460 -> 0.0467 |

Verdict: conformal is insurance with a visible premium. On COMI/FWRY it
restored coverage to roughly 90-96% at +19% to +69% wider bands and slightly
worse CRPS for every real model. On TMGH, where raw bands already covered
well, calibration sometimes shrank bands and coverage fell (e.g. ARIMA
0.96 -> 0.89). Claim "conformal protects coverage when regimes break, at a
real width cost" — not "conformal improves the forecast". No coverage
guarantee is claimed: exchangeability does not hold here.

## By period

Coverage range across the 6 models (from `results/summary.csv`):

| Ticker | Period | n | Coverage90 range |
|---|---|---|---|
| COMI.CA | 2020-2021 | 23 | 0.74-0.96 |
| COMI.CA | 2022-2023 | 23 | 0.74-0.83 |
| COMI.CA | 2024 | 12 | 0.83-0.92 |
| COMI.CA | 2025-2026 | 22 | 0.82-0.91 |
| TMGH.CA | 2020-2021 | 23 | 0.96-0.96 |
| TMGH.CA | 2022-2023 | 23 | 0.83-1.00 |
| TMGH.CA | 2024 | 12 | 0.83-0.92 |
| TMGH.CA | 2025-2026 | 22 | 0.77-0.91 |
| FWRY.CA | 2020-2021 | 4 | 0.75-1.00 |
| FWRY.CA | 2022-2023 | 23 | 0.83-0.91 |
| FWRY.CA | 2024 | 12 | 0.83-0.92 |
| FWRY.CA | 2025-2026 | 22 | 0.86-0.95 |

2022-2023 is the stress test: COMI bands were too narrow (0.74-0.83);
TMGH/FWRY held up better. Directional hit rates sit near a coin flip —
no direction skill is claimed.

## Caveats

- Yahoo adjusted-close data, not exchange-official tape; adjustment factors
  use later corporate-action knowledge; three currently-liquid survivors
  only (survivorship + selection). FWRY history starts Aug 2019.
- Expanding training windows overlap heavily: folds are not independent, so
  DM p-values and coverage binomial errors are optimistic. Per-period cells
  n=12-23 (one fold = 4-8 coverage points).
- 10-day horizon, 1,000 paths, seed 42. No transaction costs, tradability
  or portfolio claim. Ensemble conformal records used Vincentized quantile
  averages while the live ensemble pools paths, so live deltas may differ
  slightly.
- Nothing here is buy/sell advice.

