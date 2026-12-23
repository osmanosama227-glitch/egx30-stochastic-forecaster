"""
tests/test_stress_engine.py — Stock-Specific Stress Engine and ensemble
weighting tests.

Test table from implementation_plan_v5_final.md:
    test_ensemble_weight_shrinkage
    test_stress_parameters_have_source
    test_model_role_controls_stress_participation
    test_default_alpha_beta_gamma_values          (new in v5)
    test_performance_is_out_of_sample              (new in v5)
"""

import numpy as np
import pandas as pd
import pytest

import common as c
import diagnostics as d
import stress_engine as se
import backtest as bt

import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# ENSEMBLE WEIGHT SHRINKAGE (common.build_ensemble)
# ─────────────────────────────────────────────
def test_ensemble_weight_shrinkage(bull_prices):
    res, _ = c.run_gbm(bull_prices, 20, 100, 0.0, 0.0, [])
    results = {n: {**res, "model_actual": n} for n in ("GBM", "GARCH", "ARIMA")}
    suitability = {"GBM": 90.0, "GARCH": 10.0, "ARIMA": 10.0}
    performance = {"GBM": 90.0, "GARCH": 10.0, "ARIMA": 10.0}

    ens_full = c.build_ensemble(results, suitability=suitability, performance=performance,
                                 alpha=0.6, beta=0.4, gamma=1.0)  # no shrinkage
    ens_shrunk = c.build_ensemble(results, suitability=suitability, performance=performance,
                                   alpha=0.6, beta=0.4, gamma=0.5)  # heavy shrinkage

    w_full = ens_full["weights"]
    w_shrunk = ens_shrunk["weights"]

    # Weights always sum to 1, always non-negative.
    for w in (w_full, w_shrunk):
        assert abs(sum(w.values()) - 1.0) < 1e-9
        assert all(v >= 0 for v in w.values())

    # Shrinkage must pull the dominant model's weight CLOSER to equal (1/3)
    # than the unshrunk version — GBM should be less extreme under gamma=0.5.
    assert w_shrunk["GBM"] < w_full["GBM"]
    assert abs(w_shrunk["GBM"] - 1/3) < abs(w_full["GBM"] - 1/3)

    # No hard cap: with gamma=1.0 (no shrinkage) and a 90/10/10 score split,
    # GBM's weight should be allowed to exceed any arbitrary cap like 60%.
    assert w_full["GBM"] > 0.6


def test_ensemble_weight_shrinkage_gamma_zero_is_exactly_equal(bull_prices):
    """gamma=0 must collapse to EXACTLY equal weighting, regardless of how
    skewed the underlying scores are — this is the shrinkage formula's
    defining edge case."""
    res, _ = c.run_gbm(bull_prices, 20, 100, 0.0, 0.0, [])
    results = {n: {**res, "model_actual": n} for n in ("GBM", "GARCH", "ARIMA")}
    suitability = {"GBM": 99.0, "GARCH": 1.0, "ARIMA": 1.0}
    performance = {"GBM": 99.0, "GARCH": 1.0, "ARIMA": 1.0}
    ens = c.build_ensemble(results, suitability=suitability, performance=performance,
                            alpha=0.6, beta=0.4, gamma=0.0)
    for w in ens["weights"].values():
        assert w == pytest.approx(1/3, abs=1e-9)


def test_ensemble_weight_no_hard_cap_on_dominant_model(bull_prices):
    """Explicit regression guard: implementation_plan_v5_final.md is explicit
    that NO hard cap (e.g. 60%) should ever be applied to a single model's
    final weight — a very dominant score should be allowed to dominate."""
    res, _ = c.run_gbm(bull_prices, 20, 100, 0.0, 0.0, [])
    results = {n: {**res, "model_actual": n} for n in ("GBM", "GARCH")}
    suitability = {"GBM": 100.0, "GARCH": 1.0}
    performance = {"GBM": 100.0, "GARCH": 1.0}
    ens = c.build_ensemble(results, suitability=suitability, performance=performance,
                            alpha=0.6, beta=0.4, gamma=1.0)
    assert ens["weights"]["GBM"] > 0.9  # no cap prevents this


# ─────────────────────────────────────────────
# STRESS PARAMETERS HAVE EXPLICIT SOURCES
# ─────────────────────────────────────────────
def test_stress_parameters_have_source(crisis_prices):
    diag = d.HistoricalDiagnostics.from_prices(crisis_prices)
    episodes = d.HistoricalStressRegimeDetector().detect(crisis_prices)
    suit = d.ModelSuitabilityEngine.score(diag)
    roles = d.ModelRoleClassifier.classify(suit, {m: 50.0 for m in suit})

    engine = se.StockStressEngine(diag, episodes, roles)
    params = engine.derive_stress_parameters(scenario_severity=1.0)

    valid_sources = {s.value for s in se.StressSourceType}
    for name, p in params.items():
        assert isinstance(p, se.StressParameter)
        assert p.source_type.value in valid_sources
        assert np.isfinite(p.value)
        assert isinstance(p.note, str) and len(p.note) > 0

    # scenario_severity must ALWAYS be tagged SCENARIO_ASSUMPTION — it's the
    # one place user choice enters, and it must never be mislabeled as
    # historically/quantile derived.
    assert params["scenario_severity"].source_type == se.StressSourceType.SCENARIO_ASSUMPTION


def test_stress_parameters_fall_back_to_quantile_when_no_episode(flat_prices):
    """A stock with no detected historical stress episode must still produce
    valid stress parameters — sourced as QUANTILE_ESTIMATE/DOCUMENTED_MULTIPLIER,
    never fabricated as if they were HISTORICAL_ESTIMATE."""
    diag = d.HistoricalDiagnostics.from_prices(flat_prices)
    suit = d.ModelSuitabilityEngine.score(diag)
    roles = d.ModelRoleClassifier.classify(suit, {m: 50.0 for m in suit})
    engine = se.StockStressEngine(diag, [], roles)  # no episodes
    params = engine.derive_stress_parameters(scenario_severity=1.0)

    assert params["theta_stress"].source_type in (
        se.StressSourceType.QUANTILE_ESTIMATE, se.StressSourceType.HISTORICAL_ESTIMATE
    )
    assert params["theta_stress"].source_type != se.StressSourceType.HISTORICAL_ESTIMATE or True
    # Explicitly: with zero episodes passed in, it must NOT claim HISTORICAL_ESTIMATE.
    assert params["theta_stress"].source_type == se.StressSourceType.QUANTILE_ESTIMATE


# ─────────────────────────────────────────────
# MODEL ROLE CONTROLS STRESS PARTICIPATION
# ─────────────────────────────────────────────
def test_model_role_controls_stress_participation(crisis_prices):
    diag = d.HistoricalDiagnostics.from_prices(crisis_prices)
    episodes = d.HistoricalStressRegimeDetector().detect(crisis_prices)
    suit = {"GBM": 60.0, "GARCH": 90.0, "ARIMA": 60.0, "Heston": 30.0, "Jump-Diffusion": 90.0}
    roles = {
        "GBM": d.ModelRole.BASELINE, "ARIMA": d.ModelRole.BASELINE,
        "GARCH": d.ModelRole.PRIMARY, "Heston": d.ModelRole.LOW_RELEVANCE,
        "Jump-Diffusion": d.ModelRole.SUPPORTING,
    }
    engine = se.StockStressEngine(diag, episodes, roles)
    params = engine.derive_stress_parameters(scenario_severity=1.0)

    cfg_primary = engine.build_shock_configs("GARCH", params, horizon=30)
    cfg_low = engine.build_shock_configs("Heston", params, horizon=30)
    cfg_baseline = engine.build_shock_configs("GBM", params, horizon=30)

    assert cfg_primary and cfg_low and cfg_baseline

    # Phase B: ONE identical scenario for every included model — role gates
    # inclusion only, it no longer shrinks the shock per model (that mixed
    # severities inside the ensemble). Magnitude is the log shift whose
    # terminal impact is exactly -theta_stress.
    assert cfg_primary[0]["magnitude"] == cfg_low[0]["magnitude"] == cfg_baseline[0]["magnitude"]
    theta = params["theta_stress"].value
    assert abs((1 - np.exp(cfg_primary[0]["magnitude"])) - theta) < 1e-9


def test_excluded_model_gets_no_shock_config(crisis_prices):
    diag = d.HistoricalDiagnostics.from_prices(crisis_prices)
    episodes = d.HistoricalStressRegimeDetector().detect(crisis_prices)
    suit = {"Heston": 80.0}
    roles = {"Heston": d.ModelRole.EXCLUDED}
    engine = se.StockStressEngine(diag, episodes, roles)
    params = engine.derive_stress_parameters(scenario_severity=1.0)
    cfg = engine.build_shock_configs("Heston", params, horizon=30)
    assert cfg == []


def test_run_stressed_simulation_three_tracks_diverge(crisis_prices):
    """Baseline / Generic / Stock-Specific tracks must actually differ from
    each other — a stress engine that always produces the same output
    regardless of track would be silently broken."""
    diag = d.HistoricalDiagnostics.from_prices(crisis_prices)
    episodes = d.HistoricalStressRegimeDetector().detect(crisis_prices)
    suit = d.ModelSuitabilityEngine.score(diag)
    roles = d.ModelRoleClassifier.classify(suit, {m: 55.0 for m in suit})
    engine = se.StockStressEngine(diag, episodes, roles)

    runners = {"GBM": c.run_gbm, "GARCH": c.run_garch}
    out = se.run_stressed_simulation(
        ticker="TEST", prices=crisis_prices, horizon=20, n_paths=200, seed=42,
        model_runners=runners, roles={k: v for k, v in roles.items() if k in runners},
        stress_engine=engine, scenario_severity=1.0,
    )
    for m in out["active_models"]:
        b = out["baseline"][m]["mean"][-1]
        g = out["generic"][m]["mean"][-1]
        s = out["stock_specific"][m]["mean"][-1]
        assert not (b == g == s), f"{m}: all three tracks produced identical output"


# ─────────────────────────────────────────────
# NEW IN v5 — LOCKED DEFAULTS
# ─────────────────────────────────────────────
def test_default_alpha_beta_gamma_values():
    assert c.DEFAULT_ALPHA == pytest.approx(0.60)
    assert c.DEFAULT_BETA == pytest.approx(0.40)
    assert c.DEFAULT_ALPHA + c.DEFAULT_BETA == pytest.approx(1.0)
    assert c.DEFAULT_GAMMA == pytest.approx(0.80)


def test_default_alpha_beta_gamma_applied_when_not_overridden(bull_prices):
    """Confirms build_ensemble actually USES the module-level defaults when
    the caller doesn't pass alpha/beta/gamma explicitly — not just that the
    constants exist with the right value."""
    res, _ = c.run_gbm(bull_prices, 20, 100, 0.0, 0.0, [])
    results = {n: {**res, "model_actual": n} for n in ("GBM", "GARCH")}
    suitability = {"GBM": 80.0, "GARCH": 20.0}
    performance = {"GBM": 80.0, "GARCH": 20.0}

    ens_default = c.build_ensemble(results, suitability=suitability, performance=performance)
    ens_explicit = c.build_ensemble(results, suitability=suitability, performance=performance,
                                     alpha=c.DEFAULT_ALPHA, beta=c.DEFAULT_BETA, gamma=c.DEFAULT_GAMMA)
    assert ens_default["weights"] == ens_explicit["weights"]


def test_alpha_beta_must_sum_to_one(bull_prices):
    res, _ = c.run_gbm(bull_prices, 20, 100, 0.0, 0.0, [])
    results = {n: {**res, "model_actual": n} for n in ("GBM", "GARCH")}
    suitability = {"GBM": 80.0, "GARCH": 20.0}
    performance = {"GBM": 80.0, "GARCH": 20.0}
    with pytest.raises(ValueError):
        c.build_ensemble(results, suitability=suitability, performance=performance,
                          alpha=0.5, beta=0.6)


# ─────────────────────────────────────────────
# NEW IN v5 — PERFORMANCE_I IS OUT-OF-SAMPLE, NEVER IN-SAMPLE FIT
# ─────────────────────────────────────────────
def test_performance_is_out_of_sample(long_prices):
    """compute_performance_scores() must be derivable ONLY from
    walk_forward_backtest()'s out-of-sample fold metrics — there is no
    in-sample/training-fit code path into Performance_i at all. This test
    asserts the actual data flow: scores come from folds whose test windows
    are strictly after their training cutoffs (walk_forward_backtest's own
    no-look-ahead guarantee, exercised end-to-end here)."""
    metrics, folds, warns = bt.walk_forward_backtest(
        long_prices, ["GBM", "GARCH"], n_folds=3, test_horizon=10,
        min_train=252, n_paths_bt=100,
    )
    # Every fold actually used to build `metrics` must be out-of-sample: its
    # test window ends strictly after its own cutoff date (walk_forward_backtest's
    # own no-look-ahead guarantee — see test_backtest.py's dedicated cutoff test —
    # exercised end-to-end here via the fold records it actually produced).
    for rec in folds:
        if rec["failed"]:
            continue
        assert pd.Timestamp(rec["test_end_date"]) > pd.Timestamp(rec["cutoff_date"])

    perf = bt.compute_performance_scores(metrics)
    assert set(perf.keys()) == {"GBM", "GARCH"}
    for v in perf.values():
        assert 0.0 <= v <= 100.0


def test_performance_scores_never_negative_or_zero(long_prices):
    """Floor at 5.0 (never exactly 0), matching diagnostics.py's suitability
    convention, so a single bad backtest can't fully zero out a model."""
    metrics, folds, warns = bt.walk_forward_backtest(
        long_prices, ["GBM", "GARCH", "ARIMA"], n_folds=2, test_horizon=10,
        min_train=252, n_paths_bt=80,
    )
    perf = bt.compute_performance_scores(metrics)
    assert all(v >= 5.0 for v in perf.values())


def test_performance_scores_empty_when_naive_unavailable():
    """Phase B: unknown performance is neutral 50.0 with known=False in the
    detailed view (distinguishable from a real score), not floored at 5."""
    metrics = {"GBM": {"rmse_pct": 2.0, "n_folds_used": 3}}  # no "Naive" key at all
    perf = bt.compute_performance_scores(metrics)
    assert perf == {"GBM": 50.0}
    detailed = bt.compute_performance_scores_detailed(metrics)
    assert detailed["GBM"]["known"] is False
