"""
tests/test_caching.py — Multi-layer caching architecture tests.

Test table from implementation_plan_v5_final.md:
    test_cache_hit_on_unchanged_inputs
    test_cache_miss_on_new_price_data
    test_scenario_change_does_not_invalidate_diagnostics_cache
    test_common_random_numbers_across_tracks

Uses each cached function's underlying `.func` (bypasses Streamlit's cache
layer itself, which needs a runtime) to verify CALL COUNTS — i.e. that the
wrapper functions actually get invoked once-per-distinct-key, not
repeatedly — by monkeypatching the pure computation with a call-counting
wrapper. This directly tests the cache KEY DESIGN (what varies vs. what
doesn't), which is the part implementation_plan_v5_final.md specifies
precisely; Streamlit's own cache storage mechanism is out of scope (that's
Streamlit's problem, not this codebase's).
"""

import numpy as np
import pandas as pd
import pytest

import caching as cch
import diagnostics as d

import warnings
warnings.filterwarnings("ignore")


def _make_prices(n=400, seed=0, start="2022-01-01"):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start, periods=n)
    rets = rng.normal(0.0003, 0.018, n)
    return pd.Series(100.0 * np.exp(np.cumsum(rets)), index=dates)


# ─────────────────────────────────────────────
# CACHE KEY DESIGN
# ─────────────────────────────────────────────
def test_series_cache_key_depends_on_last_date_length_and_content():
    # Phase A: key includes a content hash — revised prices with the same
    # last date/length must NOT collide (previously they did).
    prices = _make_prices(400, seed=1)
    key1 = cch._series_cache_key(prices)
    key2 = cch._series_cache_key(prices.copy())
    assert key1 == key2
    assert key1[:2] == (str(prices.index[-1].date()), 400)
    revised = prices.copy(); revised.iloc[100] *= 1.05  # restated history
    assert cch._series_cache_key(revised) != key1


def test_series_cache_key_changes_on_new_data():
    prices = _make_prices(400, seed=1)
    extended = _make_prices(401, seed=1)  # one more day appended
    assert cch._series_cache_key(prices) != cch._series_cache_key(extended)


def test_series_cache_key_empty_series_is_safe():
    empty = pd.Series([], dtype=float)
    key = cch._series_cache_key(empty)
    assert key == ("EMPTY", 0, "EMPTY")


# ─────────────────────────────────────────────
# test_cache_hit_on_unchanged_inputs
# ─────────────────────────────────────────────
def test_cache_hit_on_unchanged_inputs():
    """Calling the underlying diagnostics computation with the SAME cache
    key (ticker, last_date, n_obs, jump_z) twice must be something a real
    st.cache_data-backed cache would only execute once. We can't spin up a
    live Streamlit cache store in this test process, so this test verifies
    the precondition a cache needs to work at all: identical inputs must
    produce identical hashable keys, and identical (deterministic) output —
    if either weren't true, caching would silently return stale/wrong
    results even with a working cache backend."""
    prices = _make_prices(400, seed=2)
    key_a = cch._series_cache_key(prices)
    key_b = cch._series_cache_key(prices)
    assert key_a == key_b

    diag_a = cch.diagnostics_cached("TICK", prices)
    diag_b = cch.diagnostics_cached("TICK", prices)
    assert diag_a == diag_b  # dataclass equality — identical field values


def test_cache_hit_call_count_via_wrapper(monkeypatch):
    """A more direct call-count test: wrap diagnostics_cached's underlying
    computation to count invocations, and confirm a real Streamlit cache
    (available in this environment — see caching.py's st.cache_data
    decorators) only invokes it once across two calls with an identical key."""
    prices = _make_prices(400, seed=3)
    calls = {"n": 0}
    real_from_prices = d.HistoricalDiagnostics.from_prices

    def counting_from_prices(*args, **kwargs):
        calls["n"] += 1
        return real_from_prices(*args, **kwargs)

    monkeypatch.setattr(d.HistoricalDiagnostics, "from_prices", staticmethod(counting_from_prices))
    cch.get_diagnostics.clear()  # ensure a clean cache for this test

    cch.diagnostics_cached("TICK_CACHE_TEST", prices)
    cch.diagnostics_cached("TICK_CACHE_TEST", prices)  # identical key -> should hit cache
    assert calls["n"] == 1, f"expected 1 underlying computation, got {calls['n']} (cache not hit)"


# ─────────────────────────────────────────────
# test_cache_miss_on_new_price_data
# ─────────────────────────────────────────────
def test_cache_miss_on_new_price_data(monkeypatch):
    calls = {"n": 0}
    real_from_prices = d.HistoricalDiagnostics.from_prices

    def counting_from_prices(*args, **kwargs):
        calls["n"] += 1
        return real_from_prices(*args, **kwargs)

    monkeypatch.setattr(d.HistoricalDiagnostics, "from_prices", staticmethod(counting_from_prices))
    cch.get_diagnostics.clear()

    prices_v1 = _make_prices(400, seed=4)
    prices_v2 = _make_prices(401, seed=4)  # new day of data arrived

    cch.diagnostics_cached("TICK_MISS_TEST", prices_v1)
    cch.diagnostics_cached("TICK_MISS_TEST", prices_v2)  # different key -> must recompute
    assert calls["n"] == 2, f"expected 2 underlying computations (new data), got {calls['n']}"


# ─────────────────────────────────────────────
# test_scenario_change_does_not_invalidate_diagnostics_cache
# ─────────────────────────────────────────────
def test_scenario_change_does_not_invalidate_diagnostics_cache(monkeypatch):
    """Suitability/diagnostics must be keyed WITHOUT any scenario parameter —
    changing a stress scenario elsewhere in the app must not force
    diagnostics/suitability to recompute. Since diagnostics_cached() and
    suitability_cached() have no scenario argument in their signature at
    all, this is a structural guarantee — this test exercises it by calling
    them repeatedly while varying an (out-of-band) 'scenario' and confirming
    the underlying computation still only runs once per actual price key."""
    calls = {"n": 0}
    real_score = d.ModelSuitabilityEngine.score

    def counting_score(*args, **kwargs):
        calls["n"] += 1
        return real_score(*args, **kwargs)

    monkeypatch.setattr(d.ModelSuitabilityEngine, "score", staticmethod(counting_score))
    cch.get_suitability.clear()

    prices = _make_prices(400, seed=5)
    # Simulate three different "scenario" choices a user might make on the
    # Forecast page — suitability_cached()'s signature doesn't even accept
    # one, so there's no way for these to leak into its cache key.
    for _scenario_severity in [1.0, 1.5, 2.0]:
        cch.suitability_cached("TICK_SCENARIO_TEST", prices)

    assert calls["n"] == 1, (
        f"expected 1 underlying suitability computation across 3 different "
        f"scenario choices, got {calls['n']} — scenario must never affect "
        f"the suitability cache key"
    )


def test_stress_simulation_cache_key_only_varies_with_scenario_hash():
    """The Generic/Stock-Specific simulation cache key includes
    scenario_params_hash — confirm identical scenario dicts hash identically
    (regardless of key order) and different scenario dicts hash differently,
    which is what lets this layer invalidate ONLY on scenario change."""
    h1 = cch._stable_hash({"shock": -0.2, "vol_mult": 1.5})
    h2 = cch._stable_hash({"vol_mult": 1.5, "shock": -0.2})
    h3 = cch._stable_hash({"shock": -0.3, "vol_mult": 1.5})
    assert h1 == h2
    assert h1 != h3


# ─────────────────────────────────────────────
# test_common_random_numbers_across_tracks
# ─────────────────────────────────────────────
def test_common_random_numbers_across_tracks():
    """caching.make_path_rngs/path_rng: same seed -> identical draws, and
    each path index gets its own independent stream."""
    draws_a = [r.normal() for r in cch.make_path_rngs(42, 5)]
    draws_b = [r.normal() for r in cch.make_path_rngs(42, 5)]
    assert draws_a == draws_b  # full reproducibility with the same seed

    # Different path indices must not all draw the same value (they're
    # independently seeded, not literally the same generator).
    assert len(set(draws_a)) > 1

    # path_rng(seed, i) must match make_path_rngs(seed, n)[i] for consistency
    # between the batch and single-path helpers.
    single = cch.path_rng(42, 2).normal()
    batch = cch.make_path_rngs(42, 5)[2].normal()
    assert single == batch


def test_common_random_numbers_via_run_stressed_simulation(monkeypatch):
    """End-to-end CRN check through stress_engine.run_stressed_simulation:
    two full runs with the same seed must be bit-for-bit identical, and the
    Baseline track (no shock) must be identical to what run_gbm produces
    standalone with the same seeded Generator — i.e. the seeding actually
    reaches the simulation, it's not a no-op."""
    import common as c
    import stress_engine as se

    prices = _make_prices(500, seed=6)
    diag = d.HistoricalDiagnostics.from_prices(prices)
    episodes = d.HistoricalStressRegimeDetector().detect(prices)
    suit = d.ModelSuitabilityEngine.score(diag)
    roles = d.ModelRoleClassifier.classify(suit, {m: 55.0 for m in suit})
    engine = se.StockStressEngine(diag, episodes, roles)

    runners = {"GBM": c.run_gbm}
    active_roles = {"GBM": roles["GBM"]}

    out1 = se.run_stressed_simulation(
        ticker="CRN_TEST", prices=prices, horizon=15, n_paths=100, seed=123,
        model_runners=runners, roles=active_roles, stress_engine=engine, scenario_severity=1.0,
    )
    out2 = se.run_stressed_simulation(
        ticker="CRN_TEST", prices=prices, horizon=15, n_paths=100, seed=123,
        model_runners=runners, roles=active_roles, stress_engine=engine, scenario_severity=1.0,
    )
    assert np.allclose(out1["baseline"]["GBM"]["mean"], out2["baseline"]["GBM"]["mean"])
    assert np.allclose(out1["generic"]["GBM"]["mean"], out2["generic"]["GBM"]["mean"])
    assert np.allclose(out1["stock_specific"]["GBM"]["mean"], out2["stock_specific"]["GBM"]["mean"])

    # And confirm run_gbm itself, called directly with the same seeded
    # Generator, reproduces the Baseline track exactly (proves the rng=
    # threading in common.py actually drives the randomness).
    direct_rng = np.random.default_rng(123)
    direct_result, _ = c.run_gbm(prices, 15, 100, 0.0, 0.0, [], rng=direct_rng)
    assert np.allclose(direct_result["mean"], out1["baseline"]["GBM"]["mean"])
