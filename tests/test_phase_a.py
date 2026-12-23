"""
tests/test_phase_a.py — Phase A correctness regression tests.

Covers: single drift convention (mu = E[log return]) across models, drift
shrinkage, fallback flags + ensemble duplicate exclusion, seeded
reproducibility (forecast + backtest), cache-key collisions, jump variance
not double-counted, GARCH starting from current conditional vol, Heston
daily units/Feller, ensemble weighted stats/gamma validation, report
run-config.
"""

import numpy as np
import pandas as pd
import pytest

import common as c
import caching as cch
import diagnostics as d
from backtest import walk_forward_backtest

import warnings
warnings.filterwarnings("ignore")


def _prices(rets, start="2022-01-01"):
    return pd.Series(100.0 * np.exp(np.cumsum(rets)),
                     index=pd.bdate_range(start, periods=len(rets)))


def _capture_sims(monkeypatch):
    captured = {}
    orig = c._summarize
    def wrap(sims, mu, sigma, s0, **kw):
        captured["sims"] = np.asarray(sims).copy()
        return orig(sims, mu, sigma, s0, **kw)
    monkeypatch.setattr(c, "_summarize", wrap)
    return captured


# ── 1. Drift convention ──────────────────────────────────────────────
def test_no_systematic_gbm_vs_garch_drift_gap(monkeypatch):
    """Same calibrated mu must give the same mean log-return in GBM and
    GARCH. Before Phase A the gap was ~0.5*sigma^2/day (Ito term in GBM
    only) — far larger than Monte Carlo error here."""
    rng = np.random.default_rng(4)
    prices = _prices(rng.normal(0.001, 0.02, 750))
    captured = _capture_sims(monkeypatch)
    H, N = 30, 20000
    children = np.random.SeedSequence(42).spawn(2)
    means = {}
    for name, fn, child in (("GBM", c.run_gbm, children[0]),
                            ("GARCH", c.run_garch, children[1])):
        res, _ = fn(prices, H, N, 0.0, 0.0, [], rng=np.random.default_rng(child))
        sims = captured["sims"]
        means[name] = np.log(sims[-1] / prices.iloc[-1]).mean() / H
        # Phase D: "GARCH" key now runs GJR-GARCH (skew-t); label changed,
        # drift convention being tested did not.
        assert res["model_actual"] == ("GBM" if name == "GBM"
                                       else "GJR-GARCH (skew-t)")
    assert abs(means["GBM"] - means["GARCH"]) < 0.00012


# ── 2. Drift shrinkage ───────────────────────────────────────────────
def _raw_regime_mu(lr):
    regime, _score, mu_bull, mu_bear, mu_neutral, _sigma = c.detect_regime(lr)
    return {"bull": mu_bull, "bear": mu_bear, "neutral": mu_neutral}[regime]


def test_drift_shrinkage_noise_vs_trend():
    noise = pd.Series(np.random.default_rng(1).normal(0.0, 0.02, 750))
    mu_noise, *_ = c.calibrate_drift(noise, 0.0, 0.0)
    # Pure noise: at most ~1/3 of the raw regime drift survives shrinkage.
    assert abs(mu_noise) < 0.35 * abs(_raw_regime_mu(noise))

    trend = pd.Series(np.random.default_rng(5).normal(0.004, 0.01, 750))
    mu_trend, *_ = c.calibrate_drift(trend, 0.0, 0.0)
    assert mu_trend > 0.002  # strong consistent trend survives shrinkage
    assert mu_trend > 0.6 * _raw_regime_mu(trend)

    # Sentiment is clipped to [-1, 1].
    mu_clip, *_ = c.calibrate_drift(noise, 0.0, 100.0)
    mu_one, *_ = c.calibrate_drift(noise, 0.0, 1.0)
    assert mu_clip == mu_one


# ── 3. Fallback flags + ensemble exclusion ───────────────────────────
def test_garch_fallback_is_flagged():
    prices = _prices(np.random.default_rng(2).normal(0.0, 0.02, 80))  # <100
    res, _ = c.run_garch(prices, 10, 200, 0.0, 0.0, [],
                         rng=np.random.default_rng(0))
    assert res["model_actual"] == "GBM"
    assert res["fallback_reason"]
    assert res["status"].startswith("FALLBACK")


def _fake_result(mu, model_actual, status="OK", fallback_reason=None):
    arr = np.linspace(100, 110, 10)
    return dict(mean=arr, p5=arr - 5, p25=arr - 2, p75=arr + 2, p95=arr + 5,
                mu=mu, sigma=0.02, prob_loss=0.4, model_actual=model_actual,
                status=status, fallback_reason=fallback_reason)


def test_ensemble_excludes_fallback_duplicate():
    results = {
        "GBM": _fake_result(0.001, "GBM"),
        "GARCH": _fake_result(0.001, "GBM", "FALLBACK: ran GBM", "arch missing"),
        "ARIMA": _fake_result(0.002, "ARIMA"),
    }
    ens = c.build_ensemble(results)
    assert ens["excluded_models"] == ["GARCH"]
    assert ens["weights"]["GARCH"] == 0.0
    assert ens["weights"]["GBM"] == pytest.approx(0.5)
    assert ens["weights"]["ARIMA"] == pytest.approx(0.5)


# ── 4. Seeded reproducibility ────────────────────────────────────────
def test_same_seed_identical_different_seed_differs(long_prices):
    a, _ = c.run_gbm(long_prices, 15, 500, 0.0, 0.0, [],
                     rng=np.random.default_rng(np.random.SeedSequence(42).spawn(1)[0]))
    b, _ = c.run_gbm(long_prices, 15, 500, 0.0, 0.0, [],
                     rng=np.random.default_rng(np.random.SeedSequence(42).spawn(1)[0]))
    other, _ = c.run_gbm(long_prices, 15, 500, 0.0, 0.0, [],
                         rng=np.random.default_rng(123))
    assert np.array_equal(a["mean"], b["mean"])
    assert not np.allclose(a["mean"], other["mean"])


def test_backtest_seeded_reproducible(long_prices):
    kw = dict(n_folds=3, test_horizon=5, min_train=100, n_paths_bt=100, seed=42)
    m1, _, _ = walk_forward_backtest(long_prices, ["GBM"], **kw)
    m2, _, _ = walk_forward_backtest(long_prices, ["GBM"], **kw)
    assert m1["GBM"]["rmse_pct"] == m2["GBM"]["rmse_pct"]


# ── 5. Cache-key collisions ──────────────────────────────────────────
def test_cache_key_content_hash_collision():
    prices = _prices(np.random.default_rng(3).normal(0.0, 0.02, 400))
    revised = prices.copy()
    revised.iloc[50] *= 1.10  # same last date + length, different values
    assert cch._series_cache_key(prices) != cch._series_cache_key(revised)


def test_baseline_cache_miss_on_different_sentiment():
    prices = _prices(np.random.default_rng(3).normal(0.0, 0.02, 400))
    current = {"sentiment": 0.0}
    def run_fn(_prices, horizon, n_paths, seed):
        return {"sentiment": current["sentiment"]}
    cch.get_baseline_simulation.clear()
    out1 = cch.baseline_simulation_cached("PHASE_A_TICK", prices, 10, 100, 42,
                                          run_fn, run_config={"sentiment": 0.0})
    current["sentiment"] = 0.8
    out2 = cch.baseline_simulation_cached("PHASE_A_TICK", prices, 10, 100, 42,
                                          run_fn, run_config={"sentiment": 0.8})
    assert out1["sentiment"] == 0.0
    assert out2["sentiment"] == 0.8  # not the stale first entry


def test_ensemble_weights_cache_miss_on_different_performance():
    prices = _prices(np.random.default_rng(3).normal(0.0, 0.02, 400))
    suit = {"GBM": 50.0, "GARCH": 50.0}
    cch.get_ensemble_weights.clear()
    w1 = cch.ensemble_weights_cached("PHASE_A_W", prices, suit,
                                     {"GBM": 90.0, "GARCH": 10.0}, 0.6, 0.4, 0.8)
    w2 = cch.ensemble_weights_cached("PHASE_A_W", prices, suit,
                                     {"GBM": 10.0, "GARCH": 90.0}, 0.6, 0.4, 0.8)
    assert w1["weights"]["GBM"] > w2["weights"]["GBM"]


# ── 6. Jump variance not double-counted ──────────────────────────────
def test_jump_total_variance_not_inflated(monkeypatch):
    rng = np.random.default_rng(5)
    rets = rng.normal(0.0, 0.01, 1000)
    jump_days = rng.choice(1000, 20, replace=False)
    rets[jump_days] += rng.choice([-1, 1], 20) * 0.08
    prices = _prices(rets)
    captured = _capture_sims(monkeypatch)
    res, _ = c.run_jump_diffusion(prices, 30, 20000, 0.0, 0.0, [],
                                  rng=np.random.default_rng(0))
    sims = captured["sims"]
    step = np.diff(np.log(np.vstack(
        [np.full((1, sims.shape[1]), prices.iloc[-1]), sims])), axis=0)
    ratio = step.std() / res["sigma_calib"]
    assert 0.85 < ratio < 1.15, f"simulated vol inflated/deflated: ratio={ratio:.2f}"


def test_jump_calibration_fallback_flagged():
    short = _prices(np.random.default_rng(6).normal(0.0, 0.02, 25))
    jp = d.calibrate_jump_diffusion(short)
    assert jp.status.startswith("FALLBACK")
    res, _ = c.run_jump_diffusion_calibrated(short, 10, 200, 0.0, 0.0, [],
                                             rng=np.random.default_rng(0))
    assert res["fallback_reason"]


# ── 7. GARCH starts from current conditional vol ─────────────────────
def test_garch_uses_current_vol_state():
    rng = np.random.default_rng(7)
    rets = np.concatenate([rng.normal(0, 0.005, 470), rng.normal(0, 0.05, 30)])
    prices = _prices(rets)
    res, _ = c.run_garch(prices, 10, 5000, 0.0, 0.0, [],
                         rng=np.random.default_rng(0))
    assert res["model_actual"] == "GJR-GARCH (skew-t)"  # Phase D label
    # Recent vol (5%/day) >> 252-day average; realized sim vol must reflect
    # the current state, not the unconditional average.
    assert res["sigma"] > res["sigma_calib"] * 1.2


# ── 8. Heston daily units / Feller / bounds ──────────────────────────
def test_heston_daily_units_and_feller(long_prices):
    calib = d.calibrate_heston_historical(long_prices)
    assert not isinstance(calib, dict)
    assert calib.dt == 1.0
    assert 0 < calib.kappa <= 1.0  # per day, not annualised
    assert 2 * calib.kappa * calib.theta > calib.xi ** 2  # Feller


def test_heston_core_rejects_invalid_params(long_prices):
    with pytest.raises(ValueError):
        c._run_heston_core(long_prices, 10, 100, 0.0, 0.0, [],
                           kappa=5.0, theta=0.0004, xi=0.01, rho=-0.5, v0=0.0004)


# ── 9. Ensemble consistency ──────────────────────────────────────────
def test_ensemble_weighted_headline_stats():
    results = {"GBM": _fake_result(0.0, "GBM"), "ARIMA": _fake_result(0.01, "ARIMA")}
    ens = c.build_ensemble(results, weights={"GBM": 0.75, "ARIMA": 0.25})
    assert ens["mu"] == pytest.approx(0.0025)  # weighted, not plain mean 0.005


def test_ensemble_gamma_validated_and_negative_scores_clipped():
    results = {"GBM": _fake_result(0.0, "GBM"), "ARIMA": _fake_result(0.0, "ARIMA")}
    with pytest.raises(ValueError):
        c.build_ensemble(results, suitability={"GBM": 50, "ARIMA": 50},
                         performance={"GBM": 50, "ARIMA": 50}, gamma=1.5)
    ens = c.build_ensemble(results, suitability={"GBM": -100, "ARIMA": 50},
                           performance={"GBM": -100, "ARIMA": 50})
    assert all(w >= 0 for w in ens["weights"].values())
    assert sum(ens["weights"].values()) == pytest.approx(1.0)


# ── Report run-config ────────────────────────────────────────────────
def test_pdf_report_with_run_config():
    from report import build_forecast_pdf
    from datetime import datetime
    pdf = build_forecast_pdf(
        ticker="TEST.CA", ticker_name="Test", regime="neutral",
        weight_source="equal", s0=100.0, last_price_date="01 Jan 2026",
        forecast_days=15, generated_at=datetime(2026, 1, 1),
        exp_price=105.0, exp_ret=5.0, real_ret=4.0, prob_gain=0.6,
        prob_loss=0.4, sharpe=0.5, vol_ann=30.0, signal="Model mean near/above last close",
        model_rows=[dict(model="GBM", target=105.0, ret_pct=5.0, p5=90.0,
                         p95=120.0, loss_prob_pct=40.0, signal="Model mean near/above last close")],
        risk_rows=[("VaR 95%", "-3%", "meaning")],
        run_config=dict(seed=42, n_paths=1000, models="GBM",
                        sentiment="+0.0", inflation_pct=25.0,
                        risk_free_pct=25.5, roles_provisional=True),
    )
    assert pdf.startswith(b"%PDF")
