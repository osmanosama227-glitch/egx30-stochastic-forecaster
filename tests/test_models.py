"""
tests/test_models.py — model engine regression tests.

This is the checked-in version of the ad-hoc regression script run
repeatedly during this session's audit/bugfix work: all 5 models, across
5 market scenarios and 3 horizons (75 combinations), must produce finite,
non-degenerate output with no exceptions.
"""

import numpy as np
import pytest
import common as c

import warnings
warnings.filterwarnings("ignore")

MODEL_FUNCS = {
    "GBM": c.run_gbm,
    "GARCH": c.run_garch,
    "Jump-Diffusion": c.run_jump_diffusion,
    "ARIMA": c.run_arima,
    "Heston": c.run_heston,
}

SCENARIO_FIXTURES = ["bull_prices", "bear_prices", "flat_prices", "min_length_prices", "crisis_prices"]
HORIZONS = [1, 15, 30]


@pytest.mark.parametrize("scenario", SCENARIO_FIXTURES)
@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("model_name", list(MODEL_FUNCS.keys()))
def test_model_runs_clean(request, scenario, horizon, model_name):
    prices = request.getfixturevalue(scenario)
    fn = MODEL_FUNCS[model_name]
    res, regime = fn(prices, horizon, 150, 25 / 100 / 252, 0.0, [])

    assert np.isfinite(res["mean"]).all(), f"{model_name} produced non-finite mean on {scenario} h={horizon}"
    assert np.isfinite(res["sigma"]), f"{model_name} produced non-finite sigma on {scenario} h={horizon}"
    assert np.isfinite(res["p5"]).all() and np.isfinite(res["p95"]).all()
    assert (res["p5"] <= res["p95"]).all(), "P5 must never exceed P95"
    assert 0.0 <= res["prob_loss"] <= 1.0
    assert regime in ("bull", "bear", "neutral")
    assert len(res["mean"]) == horizon


def test_summarize_reports_realized_not_calib_sigma(long_prices):
    """Regression test for the sigma-basis fix: GARCH's realized path
    volatility should be tracked separately from its flat calibration input,
    and both should be present."""
    res, _ = c.run_garch(long_prices, 20, 400, 0.0, 0.0, [])
    assert "sigma" in res and "sigma_calib" in res
    assert np.isfinite(res["sigma"]) and np.isfinite(res["sigma_calib"])
    assert res["sigma"] > 0 and res["sigma_calib"] > 0


def test_calibrate_drift_inflation_is_noop(long_prices):
    """Regression test for the inflation double-counting bug: the drift used
    to simulate the NOMINAL price path must not change with inflation_daily."""
    lr = np.log(long_prices / long_prices.shift(1)).dropna()
    mu_zero, _, _, _ = c.calibrate_drift(lr, inflation_daily=0.0, user_sentiment=0.0)
    mu_high, _, _, _ = c.calibrate_drift(lr, inflation_daily=25 / 100 / 252, user_sentiment=0.0)
    assert mu_zero == mu_high, "inflation_daily must not affect the nominal simulated drift"


def test_ensemble_equal_weight_fallback(long_prices):
    results = {n: fn(long_prices, 15, 200, 0.0, 0.0, [])[0] for n, fn in MODEL_FUNCS.items()}

    ens_none = c.build_ensemble(results, weights=None)
    assert ens_none["weight_source"] == "equal"
    assert all(abs(w - 0.2) < 1e-9 for w in ens_none["weights"].values())

    ens_partial = c.build_ensemble(results, weights={"GBM": 0.5, "GARCH": 0.5})
    assert ens_partial["weight_source"] == "equal", "incomplete weight dict must fall back to equal, not partial"

    custom = {"GBM": 0.4, "GARCH": 0.3, "Jump-Diffusion": 0.1, "ARIMA": 0.1, "Heston": 0.1}
    ens_custom = c.build_ensemble(results, weights=custom)
    assert ens_custom["weight_source"] == "backtest"
    assert ens_custom["weights"] == custom
    assert abs(sum(ens_custom["weights"].values()) - 1.0) < 1e-9


def test_ensemble_finite_and_bounded(long_prices):
    results = {n: fn(long_prices, 15, 200, 0.0, 0.0, [])[0] for n, fn in MODEL_FUNCS.items()}
    ens = c.build_ensemble(results)
    assert np.isfinite(ens["mean"]).all()
    assert (ens["p5"] <= ens["mean"]).all() and (ens["mean"] <= ens["p95"]).all()


@pytest.mark.parametrize("model_name", list(MODEL_FUNCS.keys()))
def test_shock_scenario_applies(long_prices, model_name):
    """A shock should measurably move the simulated path relative to no shock."""
    fn = MODEL_FUNCS[model_name]
    shock = [{"type": "Test Crash", "day": 5, "magnitude": -0.20,
              "volatility_multiplier": 2.0, "decay_days": 10}]
    np.random.seed(42)
    res_shocked, _ = fn(long_prices, 15, 300, 0.0, 0.0, shock)
    np.random.seed(42)
    res_plain, _ = fn(long_prices, 15, 300, 0.0, 0.0, [])
    # After the shock day, the shocked mean path should sit meaningfully
    # below the unshocked path for a -20% shock.
    assert res_shocked["mean"][-1] < res_plain["mean"][-1] * 0.95


def test_egx_bdate_range_skips_fri_sat():
    rng = c.egx_bdate_range(start="2024-01-01", periods=20)  # a Monday
    weekdays = set(d.weekday() for d in rng)
    assert 4 not in weekdays, "Friday (weekday 4) must be excluded from EGX trading calendar"
    assert 5 not in weekdays, "Saturday (weekday 5) must be excluded from EGX trading calendar"
    assert len(rng) == 20
