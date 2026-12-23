"""Phase D: GJR-GARCH skew-t, ARIMA AICc selection, regime-switching
6th model, EWMA vol blend. Synthetic series with known truth."""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pytest

import common as c
import backtest as bt
import diagnostics as d


def _prices(rets, start=100.0):
    dates = pd.bdate_range("2021-01-03", periods=len(rets) + 1)
    return pd.Series(start * np.exp(np.concatenate([[0], np.cumsum(rets)])),
                     index=dates)


def _regime_prices(n=900, seed=3):
    rng = np.random.default_rng(seed)
    mus, sds, stay = [0.001, -0.002], [0.008, 0.03], [0.98, 0.95]
    state, rets = 0, np.empty(n)
    for t in range(n):
        rets[t] = rng.normal(mus[state], sds[state])
        if rng.random() >= stay[state]:
            state = 1 - state
    return _prices(rets)


# ── 1. Skew-t innovations ────────────────────────────────────────────
def test_skewt_innovation_moments():
    rng = np.random.default_rng(0)
    x = c._skewt_innovations(rng, 300_000, eta=6.0, lam=-0.25)
    assert abs(x.mean()) < 0.01            # standardised mean 0
    assert abs(x.std() - 1.0) < 0.02       # standardised variance 1
    # Negative lambda => left tail longer than right tail.
    assert abs(np.percentile(x, 1)) > np.percentile(x, 99)
    # Fat tails vs Normal (99.9th pct of Normal = 3.09).
    assert np.percentile(np.abs(x), 99.9) > 3.4


def test_skewt_seeded_reproducible():
    a = c._skewt_innovations(np.random.default_rng(5), 1000, 8.0, -0.2)
    b = c._skewt_innovations(np.random.default_rng(5), 1000, 8.0, -0.2)
    assert np.array_equal(a, b)


# ── 2. GJR asymmetry ─────────────────────────────────────────────────
def test_gjr_asymmetry_negative_shock_raises_variance_more():
    omega, alpha, gamma, beta, s2 = 0.02, 0.04, 0.12, 0.90, 4.0
    neg = c._gjr_next_variance(omega, alpha, gamma, beta, s2, np.array([-2.0]))
    pos = c._gjr_next_variance(omega, alpha, gamma, beta, s2, np.array([2.0]))
    assert neg[0] > pos[0]
    assert neg[0] - pos[0] == pytest.approx(gamma * 4.0)


def test_garch_key_runs_gjr_skewt_with_params():
    rng = np.random.default_rng(1)
    prices = _prices(rng.normal(0.0005, 0.02, 800))
    res, _ = c.run_garch(prices, 10, 2000, 0.0, 0.0, [],
                         rng=np.random.default_rng(42))
    assert res["model_actual"] == "GJR-GARCH (skew-t)"
    assert res["fallback_reason"] is None
    par = res["garch_params"]
    assert par["eta"] is not None and par["lam"] is not None
    assert par["persistence"] == pytest.approx(
        par["alpha"] + par["beta"] + par["gamma"] / 2, abs=0.02)


def test_garch_fallback_chain_flags(monkeypatch):
    """GJR fails -> GARCH-Normal flagged; both fail -> GBM flagged."""
    rng = np.random.default_rng(1)
    prices = _prices(rng.normal(0.0005, 0.02, 800))
    orig = c._fit_garch_variant

    def fail_gjr(lp, gjr_skewt):
        if gjr_skewt:
            raise RuntimeError("simulated GJR failure")
        return orig(lp, gjr_skewt)

    monkeypatch.setattr(c, "_fit_garch_variant", fail_gjr)
    res, _ = c.run_garch(prices, 5, 500, 0.0, 0.0, [],
                         rng=np.random.default_rng(0))
    assert res["model_actual"] == "GARCH (Normal)"
    assert "FALLBACK" in res["status"] and res["fallback_reason"]

    monkeypatch.setattr(c, "_fit_garch_variant",
                        lambda lp, g: (_ for _ in ()).throw(RuntimeError("all fail")))
    res, _ = c.run_garch(prices, 5, 500, 0.0, 0.0, [],
                         rng=np.random.default_rng(0))
    assert res["model_actual"] == "GBM"
    assert "FALLBACK" in res["status"]


# ── 3. ARIMA selection ───────────────────────────────────────────────
def test_arima_selection_recovers_ar1_family():
    rng = np.random.default_rng(2)
    n, phi = 900, 0.65
    eps = rng.normal(0, 0.015, n)
    rets = np.empty(n)
    rets[0] = eps[0]
    for t in range(1, n):
        rets[t] = phi * rets[t - 1] + eps[t]
    res, _ = c.run_arima(_prices(rets), 10, 2000, 0.0, 0.0, [],
                         rng=np.random.default_rng(42))
    assert res["arima_order"] is not None
    assert res["arima_order"][0] >= 1, f"AR(1) DGP should select p>=1, got {res['arima_order']}"
    assert "AICc" in res["status"]


def test_arima_white_noise_selects_simple_order():
    rng = np.random.default_rng(6)
    res, _ = c.run_arima(_prices(rng.normal(0.0005, 0.02, 900)), 5, 500,
                         0.0, 0.0, [], rng=np.random.default_rng(0))
    assert res["arima_order"] in c.ARIMA_CANDIDATE_ORDERS
    assert res["model_actual"] == f"ARIMA{res['arima_order']}"


# ── 4. Regime-switching ──────────────────────────────────────────────
def test_regime_switching_recovers_states():
    res, _ = c.run_regime_switching(_regime_prices(), 10, 2000, 0.0, 0.0, [],
                                    rng=np.random.default_rng(42))
    assert res["model_actual"] == "Regime-Switching"
    info = res["regime_switching"]
    assert info["turbulent_sigma"] > 2 * info["calm_sigma"]
    trans = np.array(info["transition"])
    assert np.allclose(trans.sum(axis=1), 1.0)
    assert trans[0, 0] > 0.9 and trans[1, 1] > 0.8   # persistence recovered
    filt = np.array(info["filtered_probs"])
    assert filt.sum() == pytest.approx(1.0) and np.all((0 <= filt) & (filt <= 1))


def test_regime_switching_short_series_flagged_fallback():
    rng = np.random.default_rng(0)
    res, _ = c.run_regime_switching(_prices(rng.normal(0, 0.02, 120)), 5, 500,
                                    0.0, 0.0, [], rng=np.random.default_rng(0))
    assert res["model_actual"] == "GBM"
    assert "FALLBACK" in res["status"] and res["fallback_reason"]


def test_regime_switching_fit_failure_flagged(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated MS failure")
    monkeypatch.setattr(c, "MarkovRegression", boom)
    res, _ = c.run_regime_switching(_regime_prices(400), 5, 500, 0.0, 0.0, [],
                                    rng=np.random.default_rng(0))
    assert res["model_actual"] == "GBM"
    assert "simulated MS failure" in res["fallback_reason"]


# ── 5. Six-model integration ─────────────────────────────────────────
def test_six_models_registered_everywhere():
    assert c.ALL_MODEL_KEYS[-1] == "Regime-Switching"
    assert len(c.ALL_MODEL_KEYS) == 6
    for k in c.ALL_MODEL_KEYS:
        assert k in bt.MODEL_FUNCS
        assert k in d.ALL_MODELS
        assert k in c.MODEL_COLORS
    assert len(bt.MODEL_FUNCS) == 8  # 6 models + Naive + Drift RW


def test_suitability_includes_regime_switching():
    diag = d.HistoricalDiagnostics.from_prices(_regime_prices())
    scores = d.ModelSuitabilityEngine.score(diag)
    assert set(scores) == set(d.ALL_MODELS)
    assert 5.0 <= scores["Regime-Switching"] <= 100.0


def test_six_model_ensemble_and_backtest_smoke():
    prices = _regime_prices(700)
    results = {}
    children = np.random.SeedSequence(42).spawn(6)
    for i, name in enumerate(c.ALL_MODEL_KEYS):
        res, _ = bt.MODEL_FUNCS[name](prices, 10, 1000, 0.0, 0.0, [],
                                      rng=np.random.default_rng(children[i]))
        results[name] = res
    ens = c.build_ensemble(results, rng=np.random.default_rng(1))
    assert abs(sum(ens["weights"].values()) - 1.0) < 1e-9
    assert np.all(np.isfinite(ens["mean"]))

    metrics, folds, _ = bt.walk_forward_backtest(
        prices, c.ALL_MODEL_KEYS, n_folds=3, test_horizon=10,
        n_paths_bt=300, seed=42)
    assert "Regime-Switching" in metrics
    assert metrics["Regime-Switching"]["n_folds_used"] >= 1


# ── 6. EWMA vol blend ────────────────────────────────────────────────
def test_ewma_sigma_reacts_to_recent_vol():
    rng = np.random.default_rng(0)
    calm_then_wild = np.concatenate([rng.normal(0, 0.005, 400),
                                     rng.normal(0, 0.04, 30)])
    wild_then_calm = calm_then_wild[::-1].copy()
    assert c._ewma_sigma(calm_then_wild) > c._ewma_sigma(wild_then_calm)
    sigma_used, sigma_ewma = c._blended_sigma(
        pd.Series(calm_then_wild), float(np.std(calm_then_wild)))
    assert np.isfinite(sigma_used) and sigma_ewma > 0
