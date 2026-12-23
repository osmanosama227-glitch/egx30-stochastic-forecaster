"""Phase C: conformal calibration + pooled-path ensemble."""
import math

import numpy as np
import pytest

import common as c
import conformal as cf


def _rec(fold, actual, p5=90.0, p10=93.0, p25=97.0, median=100.0,
         p75=103.0, p90=107.0, p95=110.0, S0=100.0, model="GBM"):
    return dict(model=model, fold=fold, cutoff_date=f"2024-01-{fold+1:02d}",
                test_end_date=f"2024-02-{fold+1:02d}", S0=S0,
                actual_terminal=actual, mean_terminal=median,
                median_terminal=median, p5=p5, p10=p10, p25=p25,
                p75=p75, p90=p90, p95=p95, failed=False, imputed=False,
                horizon=10, quantile_log_errors={
                    q: math.log(actual) - math.log(v) for q, v in
                    [(0.05, p5), (0.10, p10), (0.25, p25), (0.50, median),
                     (0.75, p75), (0.90, p90), (0.95, p95)]})


# ── conformal quantile math ──
def test_finite_sample_correction():
    # n=9, level 0.9 -> ceil(10*0.9)=9th order stat = max
    vals = list(range(1, 10))
    assert cf.conformal_quantile(vals, 0.9) == 9
    # n=19, level 0.9 -> ceil(20*0.9)=18th
    assert cf.conformal_quantile(list(range(1, 20)), 0.9) == 18
    assert cf._finite_sample_level(0.9, 9) == 1.0
    assert cf._finite_sample_level(0.5, 9) == pytest.approx(5 / 9)


def test_weighted_quantile_recency():
    vals = [0.0] * 9 + [1.0]  # only most recent is large
    unweighted = cf.conformal_quantile(vals, 0.5)
    weights = cf._recency_weights(10, half_life_folds=1.0)
    weighted = cf.conformal_quantile(vals, 0.5, weights=weights)
    assert unweighted == 0.0
    assert weighted == 1.0  # recent folds dominate


def test_small_n_refusal():
    calib = cf.calibrate_conformal([_rec(i, 100.0) for i in range(5)])
    assert calib["status"] == "INSUFFICIENT"
    assert calib["n_calibration"] == 5
    # applying insufficient calibration changes nothing
    q = {0.05: 90.0, 0.50: 100.0, 0.95: 110.0}
    assert cf.apply_conformal_quantiles(q, calib) == q
    assert cf.calibration_version(calib) == "none"


def test_interval_delta_widens_overconfident():
    # Actuals regularly outside [90,110]: half at 120 (log miss ~0.087)
    recs = [_rec(i, 120.0 if i % 2 else 100.0) for i in range(20)]
    calib = cf.calibrate_conformal(recs, half_life_folds=None)
    assert calib["status"] == "OK"
    assert calib["interval_deltas"]["0.90"] > 0.05
    adj = cf.apply_conformal_quantiles({0.05: 90.0, 0.50: 100.0, 0.95: 110.0}, calib)
    assert adj[0.95] == pytest.approx(120.0, abs=0.5)  # widened to typical miss
    assert adj[0.05] < 90.0 and adj[0.50] == 100.0  # median untouched (interval method)


def test_negative_delta_shrinks_but_never_inverts():
    # Actuals always dead centre: bands far too wide -> delta negative.
    recs = [_rec(i, 100.0) for i in range(20)]
    calib = cf.calibrate_conformal(recs, half_life_folds=None)
    assert calib["interval_deltas"]["0.90"] < 0
    adj = cf.apply_conformal_quantiles(
        {0.05: 90.0, 0.25: 97.0, 0.50: 100.0, 0.75: 103.0, 0.95: 110.0}, calib)
    vals = [adj[q] for q in sorted(adj)]
    assert vals == sorted(vals) and vals[0] > 0 and vals[-1] > vals[0]
    assert adj[0.95] < 110.0  # actually shrank


def test_quantile_method_monotonic():
    rng = np.random.default_rng(3)
    recs = [_rec(i, float(100 * np.exp(rng.normal(0.05, 0.15)))) for i in range(30)]
    calib = cf.calibrate_conformal(recs, method="quantile")
    adj = cf.apply_conformal_quantiles(
        {q: v for q, v in [(0.05, 90.), (0.10, 93.), (0.25, 97.), (0.50, 100.),
                           (0.75, 103.), (0.90, 107.), (0.95, 110.)]}, calib)
    vals = [adj[q] for q in sorted(adj)]
    assert vals == sorted(vals)


def test_apply_result_scales_with_sqrt_t_over_h():
    recs = [_rec(i, 120.0 if i % 2 else 100.0) for i in range(20)]
    calib = cf.calibrate_conformal(recs, half_life_folds=None)
    H = 10
    result = {k: np.full(H, v) for k, v in
              [("p5", 90.), ("p10", 93.), ("p25", 97.), ("median", 100.),
               ("p75", 103.), ("p90", 107.), ("p95", 110.)]}
    out = cf.apply_conformal_result(result, calib)
    # terminal widened most, first step least; raw recorded
    assert out["p95"][-1] > out["p95"][0] > 110.0
    assert out["raw_terminal_interval"]["p95"] == 110.0
    assert out["calibrated_terminal_interval"]["p95"] == pytest.approx(out["p95"][-1])
    assert result["p95"][-1] == 110.0  # original untouched


def test_coverage_improves_on_overconfident_dgp():
    """Known truth: actual logret ~ N(0, 0.10) but bands claim sigma=0.05.
    Raw 90% coverage ~59%; conformal from past folds must move it up."""
    rng = np.random.default_rng(11)
    recs = []
    for i in range(60):
        actual = 100 * np.exp(rng.normal(0, 0.10))
        recs.append(_rec(i, actual, p5=100*np.exp(-1.645*0.05),
                         p10=100*np.exp(-1.282*0.05), p25=100*np.exp(-0.674*0.05),
                         median=100.0, p75=100*np.exp(0.674*0.05),
                         p90=100*np.exp(1.282*0.05), p95=100*np.exp(1.645*0.05)))
    ev = cf.conformal_oos_evaluation(recs, burn_in=20, include_ensemble=False)
    m = ev["models"]["GBM"]
    assert m["before"]["coverage90"] < 0.75
    assert m["after"]["coverage90"] > m["before"]["coverage90"] + 0.1
    assert m["after"]["coverage90"] > 0.80
    assert m["after"]["width90_pct"] > m["before"]["width90_pct"]


def test_leakage_permutation():
    """Shuffling future folds' actuals must not change calibration deltas
    used for earlier outer folds (calibration uses past folds only)."""
    rng = np.random.default_rng(5)
    recs = [_rec(i, float(100 * np.exp(rng.normal(0, 0.12)))) for i in range(25)]
    # deltas as a function of outer fold, via calibrate on prior folds
    def deltas(records):
        usable = cf._usable_records(records)
        return [cf.calibrate_conformal([r for r in usable if r["fold"] < f])
                ["interval_deltas"].get("0.90")
                for f in range(8, 15)]
    base = deltas(recs)
    shuffled = [dict(r) for r in recs]
    future_actuals = [r["actual_terminal"] for r in shuffled[15:]]
    rng.shuffle(future_actuals)
    for r, a in zip(shuffled[15:], future_actuals):
        r["actual_terminal"] = a * 3.0  # drastically change the future
    assert deltas(shuffled) == base


# ── pooled-path ensemble ──
def _result(paths, S0=100.0, mu=0.0, model_actual="GBM"):
    sims = np.asarray(paths, dtype=float)
    return c._summarize(sims, mu, 0.02, S0, model_actual=model_actual)


def test_pooled_wider_than_vincentized_when_models_disagree():
    rng = np.random.default_rng(0)
    H, N = 10, 4000
    low = 80 * np.exp(np.cumsum(rng.normal(0, 0.005, (H, N)), axis=0))
    high = 120 * np.exp(np.cumsum(rng.normal(0, 0.005, (H, N)), axis=0))
    results = {"GBM": _result(low, model_actual="GBM"),
               "GARCH": _result(high, model_actual="GARCH")}
    ens = c.build_ensemble(results, rng=np.random.default_rng(1))
    assert ens["ensemble_method"] == "pooled_mixture"
    pooled_width = ens["p95"][-1] - ens["p5"][-1]
    # Vincentized width for comparison
    vinc_p5 = 0.5 * (results["GBM"]["p5"][-1] + results["GARCH"]["p5"][-1])
    vinc_p95 = 0.5 * (results["GBM"]["p95"][-1] + results["GARCH"]["p95"][-1])
    assert pooled_width > (vinc_p95 - vinc_p5) * 1.2
    # mixture median sits between the two model centres
    assert 80 < ens["median"][-1] < 120


def test_pooled_weights_and_reproducibility():
    rng = np.random.default_rng(0)
    H, N = 5, 2000
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (H, N)), axis=0))
    b = 100 * np.exp(np.cumsum(rng.normal(0.02, 0.01, (H, N)), axis=0))
    results = {"GBM": _result(a, model_actual="GBM"),
               "GARCH": _result(b, model_actual="GARCH")}
    e1 = c.build_ensemble(results, weights={"GBM": 0.75, "GARCH": 0.25},
                          rng=np.random.default_rng(42))
    e2 = c.build_ensemble(results, weights={"GBM": 0.75, "GARCH": 0.25},
                          rng=np.random.default_rng(42))
    assert e1["pool_counts"] == {"GBM": 3750, "GARCH": 1250}
    assert np.allclose(e1["median"], e2["median"])
    assert np.allclose(e1["p95"], e2["p95"])
    assert 0.0 <= e1["prob_loss"] <= 1.0
    assert e1["terminal_es95_loss_pct"] >= 0


def test_vincentization_fallback_flagged_without_paths():
    def bare(mean):
        return dict(mean=np.full(5, mean), p5=np.full(5, mean-5),
                    p25=np.full(5, mean-2), median=np.full(5, mean),
                    p75=np.full(5, mean+2), p95=np.full(5, mean+5),
                    mu=0.0, sigma=0.02, prob_loss=0.5, model_actual="GBM")
    r2 = bare(110.0); r2["model_actual"] = "GARCH"
    ens = c.build_ensemble({"GBM": bare(100.0), "GARCH": r2})
    assert ens["ensemble_method"] == "vincentization_fallback"
    assert ens["median"][-1] == pytest.approx(105.0)


def test_retained_paths_capped():
    rng = np.random.default_rng(0)
    sims = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (30, 50000)), axis=0))
    res = _result(sims)
    assert res["paths"].shape == (30, c.RETAINED_PATHS)
    assert res["S0"] == 100.0
