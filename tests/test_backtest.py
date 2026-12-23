"""
tests/test_backtest.py — walk-forward backtest engine tests.
Checked-in version of the ad-hoc edge-case tests run during this session
(insufficient data, borderline data, single model, bad model name, and a
mid-run model failure that must not kill the whole backtest).
"""

import numpy as np
import pandas as pd
import pytest
import backtest as bt

import warnings
warnings.filterwarnings("ignore")


def test_full_backtest_runs_clean(long_prices):
    """Note: bt.MODEL_FUNCS now includes 'Naive' as a registered entry
    (implementation_plan_v5_final.md step 4: Naive baseline, always computed
    for out-of-sample Performance_i normalization), so a request for "all
    models" now naturally includes it — Phase B adds Drift RW too: 7 entries."""
    metrics, folds, warns = bt.walk_forward_backtest(
        long_prices, list(bt.MODEL_FUNCS.keys()), n_folds=5, test_horizon=10,
        min_train=252, n_paths_bt=150,
    )
    # Phase B: convergence warnings are surfaced, not hidden — warns may be non-empty.
    assert isinstance(warns, list)
    # Phase D: 6 models + Naive + Drift RW = 8 registered.
    assert len(metrics) == len(bt.MODEL_FUNCS) == 8
    assert bt.NAIVE_KEY in metrics
    for m, v in metrics.items():
        assert v["n_folds_used"] == 5
        assert np.isfinite(v["rmse_pct"]) and v["rmse_pct"] > 0
        # Phase B: Naive directional accuracy is NaN (n/a), not a misleading 0%.
        if m == bt.NAIVE_KEY:
            assert np.isnan(v["directional_accuracy"])
        else:
            assert 0.0 <= v["directional_accuracy"] <= 1.0
    assert len(folds) == 5 * len(metrics)  # n_folds * n_models(incl. Naive)

    # Naive must be usable for out-of-sample Performance_i normalization...
    perf = bt.compute_performance_scores(metrics)
    assert bt.NAIVE_KEY not in perf  # ...but never receive a Performance_i score itself
    # ...and must never receive an actual ensemble weight (it's a comparison
    # reference, not an ensemble candidate — see compute_backtest_weights).
    weights = bt.compute_backtest_weights(metrics)
    assert bt.NAIVE_KEY not in weights


def test_no_look_ahead_cutoff_never_includes_test_window(long_prices):
    """Each fold's training window must end strictly before its test window."""
    cutoffs = bt._fold_cutoffs(len(long_prices), n_folds=5, test_horizon=10, min_train=252)
    for cutoff in cutoffs:
        assert cutoff + 1 + 10 <= len(long_prices)
    # cutoffs must be non-decreasing and each test window must not overlap
    # the next fold's training data incorrectly (folds are sequential, non-overlapping)
    for a, b in zip(cutoffs, cutoffs[1:]):
        assert b > a


def test_insufficient_data_returns_empty_with_warning():
    short = pd.Series(
        100 * np.exp(np.cumsum(np.random.RandomState(0).normal(0, 0.02, 100))),
        index=pd.bdate_range("2024-01-01", periods=100),
    )
    metrics, folds, warns = bt.walk_forward_backtest(
        short, ["GBM", "GARCH"], n_folds=5, test_horizon=10, min_train=252
    )
    assert metrics == {}
    assert folds == []
    assert len(warns) == 1
    assert "Not enough history" in warns[0]


def test_borderline_data_length_produces_all_folds():
    n = 252 + 5 * 10 + 1
    prices = pd.Series(
        100 * np.exp(np.cumsum(np.random.RandomState(3).normal(0, 0.015, n))),
        index=pd.bdate_range("2020-01-01", periods=n),
    )
    metrics, folds, warns = bt.walk_forward_backtest(
        prices, ["GBM"], n_folds=5, test_horizon=10, min_train=252
    )
    assert warns == []
    assert metrics["GBM"]["n_folds_used"] == 5


def test_single_model_backtest_and_weight_is_1(long_prices):
    metrics, folds, warns = bt.walk_forward_backtest(
        long_prices, ["ARIMA"], n_folds=3, test_horizon=5, min_train=200
    )
    weights = bt.compute_backtest_weights(metrics)
    assert weights == {"ARIMA": 1.0}


def test_unknown_model_name_skipped_gracefully(long_prices):
    metrics, folds, warns = bt.walk_forward_backtest(
        long_prices, ["NotAModel", "GBM"], n_folds=2, test_horizon=5, min_train=200
    )
    assert "GBM" in metrics
    assert "NotAModel" not in metrics
    assert any("Unknown model" in w for w in warns)


def test_mid_backtest_model_failure_does_not_kill_run(long_prices, monkeypatch):
    calls = {"n": 0}
    orig = bt.MODEL_FUNCS["ARIMA"]

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated ARIMA failure")
        return orig(*args, **kwargs)

    monkeypatch.setitem(bt.MODEL_FUNCS, "ARIMA", flaky)

    metrics, folds, warns = bt.walk_forward_backtest(
        long_prices, ["ARIMA", "GBM"], n_folds=3, test_horizon=5, min_train=200
    )
    assert metrics["ARIMA"]["n_folds_used"] == 2  # one fold excluded
    assert metrics["GBM"]["n_folds_used"] == 3     # unaffected
    assert any("failed on fold" in w for w in warns)
    failed_records = [f for f in folds if f["model"] == "ARIMA" and f["failed"]]
    assert len(failed_records) == 1


def test_compute_backtest_weights_no_valid_models_returns_none():
    metrics = {"GBM": {"rmse_pct": np.nan, "n_folds_used": 0}}
    assert bt.compute_backtest_weights(metrics) is None


def test_compute_backtest_weights_favors_lower_rmse():
    # Phase B: 3 models (with N=2 the 40% cap floor 1/N forces 0.5/0.5).
    metrics = {
        "GBM":   {"rmse_pct": 2.0, "n_folds_used": 5},
        "GARCH": {"rmse_pct": 4.0, "n_folds_used": 5},
        "Heston": {"rmse_pct": 4.0, "n_folds_used": 5},
    }
    w = bt.compute_backtest_weights(metrics)
    assert w["GBM"] > w["GARCH"], "lower out-of-sample RMSE must earn a higher weight"
    assert abs(sum(w.values()) - 1.0) < 1e-9
