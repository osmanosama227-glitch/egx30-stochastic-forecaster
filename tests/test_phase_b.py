"""Phase B regression tests: distributional backtest, ensemble OOS,
weights/performance rescale, DM, stress coherence, suitability."""
import copy
import numpy as np
import pandas as pd
import pytest

import backtest as bt
import common as c
import diagnostics as d
import stress_engine as se


def _prices(n=900, seed=3, sigma=0.02, mu=0.0004):
    rng = np.random.default_rng(seed)
    dates, day = [], pd.Timestamp("2020-01-05")
    while len(dates) < n:
        if day.weekday() not in (4, 5):
            dates.append(day)
        day += pd.Timedelta(days=1)
    rets = rng.normal(mu, sigma, n)
    return pd.Series(100 * np.exp(np.cumsum(rets)), index=pd.DatetimeIndex(dates))


# ── folds ────────────────────────────────────────────────────────────────
def test_fold_generation_count_nonoverlap_min_train():
    cutoffs = bt._fold_cutoffs(1500, n_folds=25, test_horizon=10, min_train=250)
    assert len(cutoffs) == 25
    assert cutoffs[0] + 1 >= 250
    for a, b in zip(cutoffs, cutoffs[1:]):
        assert b - a == 10  # non-overlapping, step = horizon
    assert cutoffs[-1] + 1 + 10 == 1500
    # not enough history -> fewer folds, never below min_train
    short = bt._fold_cutoffs(300, n_folds=25, test_horizon=10, min_train=250)
    assert all(cut + 1 >= 250 for cut in short) and len(short) == 5


def test_defaults_are_phase_b():
    import inspect
    sig = inspect.signature(bt.walk_forward_backtest)
    assert sig.parameters["n_folds"].default == 25
    # Phase D lowered default 2000->1000 (ARIMA/MS fits dominate runtime, ~1 min)
    assert sig.parameters["n_paths_bt"].default == 1000
    assert sig.parameters["min_train"].default == 250


# ── scoring primitives on known distributions ────────────────────────────
def test_pinball_crps_coverage_known():
    assert bt.pinball_loss(0.5, actual=10.0, forecast=8.0) == pytest.approx(1.0)
    assert bt.pinball_loss(0.05, actual=0.0, forecast=10.0) == pytest.approx(9.5)
    # CRPS of degenerate sample at actual = 0; shifted by d -> |d|
    assert bt.crps_from_samples(np.full(100, 5.0), 5.0) == pytest.approx(0.0, abs=1e-9)
    assert bt.crps_from_samples(np.full(100, 5.0), 7.0) == pytest.approx(2.0)
    # CRPS normal approx: samples N(0,1), actual 0 -> ~0.234
    rng = np.random.default_rng(0)
    assert bt.crps_from_samples(rng.normal(0, 1, 20000), 0.0) == pytest.approx(0.234, abs=0.01)
    assert bt.interval_coverage(5, 0, 10) is True
    assert bt.interval_coverage(15, 0, 10) is False


def test_backtest_distributional_metrics_present():
    metrics, folds, _ = bt.walk_forward_backtest(
        _prices(), ["GBM"], n_folds=12, test_horizon=10, min_train=250, n_paths_bt=300)
    for m in ["GBM", "Naive", "Drift RW"]:
        v = metrics[m]
        for k in ["log_rmse", "coverage50", "coverage80", "coverage90", "crps",
                  "pinball5", "pinball50", "pinball95", "mc_se_pct", "n_folds_failed"]:
            assert k in v, (m, k)
    assert np.isnan(metrics["Naive"]["directional_accuracy"])
    assert metrics["Naive"]["coverage90"] == 0.0
    rec = [f for f in folds if f["model"] == "GBM"][0]
    for k in ["actual_terminal", "median_terminal", "p5", "p95", "log_residual",
              "quantile_log_errors", "coverage90", "crps"]:
        assert k in rec


# ── ensemble OOS leakage ─────────────────────────────────────────────────
def test_ensemble_oos_uses_only_past_folds():
    metrics, folds, _ = bt.walk_forward_backtest(
        _prices(), ["GBM", "GARCH", "ARIMA"], n_folds=14, test_horizon=10,
        min_train=250, n_paths_bt=200)
    out1 = bt.ensemble_oos_evaluation(folds, burn_in=8)
    assert out1["n_outer_folds"] == 6
    assert set(out1["strategies"]) == {"Weighted Ensemble", "Equal Ensemble", "Naive", "Drift RW"}
    w1 = {r["fold"]: r["weights"] for r in out1["outer_fold_records"]
          if r["strategy"] == "Weighted Ensemble"}
    # Permute/corrupt FUTURE folds (fold >= 11): earlier outer weights unchanged
    folds2 = copy.deepcopy(folds)
    for r in folds2:
        if r["fold"] >= 11:
            r["sq_log_error"] = 999.0
            r["rmse_pct"] = 999.0
            r["log_rmse"] = 999.0
    out2 = bt.ensemble_oos_evaluation(folds2, burn_in=8)
    w2 = {r["fold"]: r["weights"] for r in out2["outer_fold_records"]
          if r["strategy"] == "Weighted Ensemble"}
    for f in [8, 9, 10]:
        assert w1[f] == w2[f], f"outer fold {f} weights leaked future data"


def test_failure_penalised_not_dropped(monkeypatch):
    orig = bt.MODEL_FUNCS["GBM"]
    calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return orig(*a, **k)
    monkeypatch.setitem(bt.MODEL_FUNCS, "GBM", flaky)
    metrics, folds, _ = bt.walk_forward_backtest(
        _prices(), ["GBM", "ARIMA"], n_folds=6, test_horizon=10,
        min_train=250, n_paths_bt=200)
    failed = [f for f in folds if f["model"] == "GBM" and f["failed"]]
    assert len(failed) == 1 and failed[0]["imputed"] is True
    assert np.isfinite(failed[0]["sq_log_error"])  # worst-fold loss imputed
    assert metrics["GBM"]["n_folds_failed"] == 1
    assert metrics["GBM"]["coverage90"] < 1.0  # failure counts as miss


# ── weights / performance / roles ────────────────────────────────────────
def test_weights_cap_shrink_worse_than_naive():
    metrics = {
        "GBM": {"log_rmse": 0.05, "rmse_pct": 5.0, "n_folds_used": 25},
        "GARCH": {"log_rmse": 0.06, "rmse_pct": 6.0, "n_folds_used": 25},
        "ARIMA": {"log_rmse": 0.07, "rmse_pct": 7.0, "n_folds_used": 25},
        "Heston": {"log_rmse": 0.20, "rmse_pct": 20.0, "n_folds_used": 25},  # worse than naive
        "Naive": {"log_rmse": 0.10, "rmse_pct": 10.0, "n_folds_used": 25},
        "Drift RW": {"log_rmse": 0.09, "rmse_pct": 9.0, "n_folds_used": 25},
    }
    w = bt.compute_backtest_weights(metrics)
    assert w["Heston"] == 0.0
    assert "Naive" not in w and "Drift RW" not in w
    assert max(w.values()) <= 0.40 + 1e-9
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["GBM"] > w["GARCH"] > 0


def test_performance_rescale_and_primary_reachable():
    metrics = {
        "GBM": {"log_rmse": 0.096, "n_folds_used": 25},     # 4% better than naive
        "GARCH": {"log_rmse": 0.104, "n_folds_used": 25},   # 4% worse
        "Heston": {"log_rmse": np.nan, "n_folds_used": 0},  # unknown
        "Naive": {"log_rmse": 0.100, "n_folds_used": 25},
    }
    scores = bt.compute_performance_scores(metrics)
    assert scores["GBM"] == pytest.approx(60.0)
    assert scores["GARCH"] == pytest.approx(40.0)
    assert scores["Heston"] == 50.0
    assert bt.compute_performance_scores_detailed(metrics)["Heston"]["known"] is False
    roles = d.ModelRoleClassifier.classify(
        {"GARCH": 75.0, "Heston": 40.0}, {"GARCH": 55.0, "Heston": 40.0})
    assert roles["GARCH"] == d.ModelRole.PRIMARY


def test_diebold_mariano_known():
    rng = np.random.default_rng(1)
    base = rng.chisquare(2, 200)
    better = base * 0.8
    dm = bt.diebold_mariano(better, base)
    assert dm["stat"] < 0 and dm["p_value"] < 0.05 and dm["n"] == 200
    same = bt.diebold_mariano(base, base)
    assert same["mean_diff"] == pytest.approx(0.0)
    assert np.isnan(bt.diebold_mariano([1, 2], [1, 2])["p_value"])


# ── stress coherence ─────────────────────────────────────────────────────
def _engine(theta_dd=-0.8, duration=25, severity_roles=None):
    diag = d.HistoricalDiagnostics.from_prices(_prices(600, sigma=0.03))
    ep = d.StressEpisode(start_date="2022-01-01", end_date="2022-02-01",
                         duration=duration, maximum_drawdown=theta_dd,
                         maximum_rolling_volatility=0.9, extreme_return_count=30,
                         stress_score=90.0, detection_reason="test")
    roles = severity_roles or {m: d.ModelRole.SUPPORTING for m in
                               ["GBM", "GARCH", "ARIMA", "Heston", "Jump-Diffusion"]}
    return se.StockStressEngine(diag, [ep], roles)


def test_stress_cap_severity_lambda_same_shock():
    eng = _engine()
    with pytest.raises(ValueError):
        eng.derive_stress_parameters(scenario_severity=0)
    with pytest.raises(ValueError):
        eng.derive_stress_parameters(scenario_severity=5)
    params = eng.derive_stress_parameters(scenario_severity=3.0)
    assert params["theta_stress"].value <= 0.95
    assert params["lambda_stress"].value <= 1.0
    cfgs = {m: eng.build_shock_configs(m, params, horizon=30)[0]
            for m in ["GBM", "GARCH", "ARIMA", "Heston", "Jump-Diffusion"]}
    mags = {cfg["magnitude"] for cfg in cfgs.values()}
    assert len(mags) == 1  # identical scenario
    assert cfgs["Jump-Diffusion"]["jump_lambda"] == params["lambda_stress"].value
    assert cfgs["GBM"]["spread_days"] == 25
    assert cfgs["GBM"]["decay_days"] <= 30
    # spread shock reaches exactly -theta at end of spread, never below -95%
    sims = np.full((30, 10), 100.0)
    out = c.apply_shocks(sims, [cfgs["GBM"]], 30, 100.0, rng=np.random.default_rng(0))
    assert out[-1, 0] == pytest.approx(100 * (1 - params["theta_stress"].value), rel=0.02)
    # deterministic spread floor is 5.0; vol noise may go below, but the
    # capped noise sd must not annihilate paths toward zero
    assert out.min() > 0.5


def test_stress_expected_shortfall_reported():
    prices = _prices(600, sigma=0.03)
    eng = _engine()
    out = se.run_stressed_simulation(
        ticker="TEST", prices=prices, horizon=20, n_paths=500, seed=42,
        model_runners={"GBM": c.run_gbm, "Jump-Diffusion": c.run_jump_diffusion},
        roles={"GBM": d.ModelRole.BASELINE, "Jump-Diffusion": d.ModelRole.SUPPORTING},
        stress_engine=eng, scenario_severity=1.0)
    for track in ["baseline", "generic", "stock_specific"]:
        for m in ["GBM", "Jump-Diffusion"]:
            assert np.isfinite(out["expected_shortfall"][track][m])
    assert out["expected_shortfall"]["stock_specific"]["GBM"] > \
        out["expected_shortfall"]["baseline"]["GBM"]
    # generic shock scales with vol: config magnitude present + formula note
    assert "sigma" in out["generic_scenario_note"] or "σ" in out["generic_scenario_note"]


# ── suitability ──────────────────────────────────────────────────────────
def test_suitability_garch_clustered_vs_iid_and_ranges():
    rng = np.random.default_rng(5)
    iid = _prices(1500, seed=5, sigma=0.02)
    # clustered: GARCH-like
    n, var, rets = 1500, 0.0004, []
    for _ in range(n):
        r = rng.normal(0, np.sqrt(var))
        rets.append(r)
        var = 0.00002 + 0.10 * r ** 2 + 0.88 * var
    clustered = pd.Series(100 * np.exp(np.cumsum(rets)), index=iid.index)
    s_iid = d.ModelSuitabilityEngine.score(d.HistoricalDiagnostics.from_prices(iid))
    s_cl = d.ModelSuitabilityEngine.score(d.HistoricalDiagnostics.from_prices(clustered))
    assert s_cl["GARCH"] > s_iid["GARCH"] + 10
    for s in (s_iid, s_cl):
        assert all(5.0 <= v <= 100.0 for v in s.values())
    diag = d.HistoricalDiagnostics.from_prices(clustered)
    assert diag.squared_autocorr_lag1 > 0.05
    assert 0.01 < diag.vol_of_vol < 1.0  # annualised-vol units, not 1e-4


def test_summarize_median_es_mcse():
    res, _ = c.run_gbm(_prices(400), 10, 2000, 0.0, 0.0, [], rng=np.random.default_rng(42))
    assert len(res["median"]) == 10 and len(res["p10"]) == 10
    assert res["p5"][-1] <= res["median"][-1] <= res["p95"][-1]
    assert res["terminal_es95_loss_pct"] > 0
    assert res["mc_se_terminal_mean"] > 0
