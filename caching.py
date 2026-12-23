"""
caching.py — Multi-layer caching architecture for the EGX30 Stochastic Forecaster
(Locked Decision 10 in implementation_plan_v5_final.md).

Purpose: the three-track Monte Carlo (Baseline / Generic / Stock-Specific,
100k paths each by default) must not be recomputed on every minor UI
interaction. This module wraps diagnostics, calibration, suitability,
ensemble weights, and the simulation tracks with Streamlit's cache, keyed
EXACTLY as specified in the plan's Caching Architecture table — not on the
raw price DataFrame/Series (slow/unstable to hash), but on small hashable
keys: (ticker, last_price_date, n_observations[, extra params]).

Convention used throughout: any parameter prefixed with `_` is excluded
from Streamlit's cache-key hashing (Streamlit's documented convention) —
those are the "real" objects (price Series, etc.) the cached function
needs to do its work; the *hashable* leading params are the actual cache
key and must fully describe when the result should change.

Phase A: keys now include a CONTENT hash of the price series (index +
values) and, for simulations/weights, hashes of the full run configuration
(models, weights, sentiment, inflation, thresholds, suitability,
performance). Before Phase A, same (ticker, last_date, n_obs) with revised
prices — or same horizon/seed with different sentiment — silently returned
the first cached result. All caches are bounded with max_entries.
"""

from __future__ import annotations

import hashlib
import json
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

import diagnostics as diag_mod
from diagnostics import (
    HistoricalDiagnostics,
    HistoricalStressRegimeDetector,
    ModelSuitabilityEngine,
    ModelRoleClassifier,
    calibrate_heston_historical,
    calibrate_jump_diffusion,
    DEFAULT_JUMP_Z_THRESHOLD,
)


# ─────────────────────────────────────────────
# CACHE-KEY HELPERS
# ─────────────────────────────────────────────
def _series_content_hash(prices: pd.Series) -> str:
    """Hash of index + values, so revised/adjusted prices with the same
    last date and length do NOT collide (Phase A)."""
    idx = np.asarray(prices.index.view("int64")) if hasattr(prices.index, "view") \
        else np.asarray([hash(str(x)) for x in prices.index], dtype=np.int64)
    vals = np.asarray(prices.values, dtype=np.float64)
    h = hashlib.sha256()
    h.update(idx.tobytes()); h.update(vals.tobytes())
    return h.hexdigest()[:16]


def _series_cache_key(prices: pd.Series) -> tuple:
    """(last_price_date, n_observations, content_hash). The content hash is
    what makes restated/adjusted history invalidate the cache."""
    if prices is None or len(prices) == 0:
        return ("EMPTY", 0, "EMPTY")
    last_date = prices.index[-1]
    last_date_str = str(last_date.date()) if hasattr(last_date, "date") else str(last_date)
    return (last_date_str, int(len(prices)), _series_content_hash(prices))


def _stable_hash(obj) -> str:
    """Deterministic short hash for scenario-parameter dicts, used as the
    'scenario_params_hash' cache key component for Generic/Stock-Specific
    stress simulations. json.dumps(sort_keys=True) keeps it stable across
    dict-ordering differences."""
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


# ─────────────────────────────────────────────
# LAYER 1 — HISTORICAL DIAGNOSTICS
# key: (ticker, last_price_date, n_observations)
# invalidated when: new price data arrives for that ticker
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def get_diagnostics(ticker: str, last_date: str, n_obs: int, content_hash: str,
                     jump_z_threshold: float, _prices: pd.Series) -> HistoricalDiagnostics:
    return HistoricalDiagnostics.from_prices(_prices, z_threshold=jump_z_threshold)


def diagnostics_cached(ticker: str, prices: pd.Series,
                        jump_z_threshold: float = DEFAULT_JUMP_Z_THRESHOLD) -> HistoricalDiagnostics:
    last_date, n_obs, content_hash = _series_cache_key(prices)
    return get_diagnostics(ticker, last_date, n_obs, content_hash, jump_z_threshold, prices)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def get_stress_episodes(ticker: str, last_date: str, n_obs: int, content_hash: str, _prices: pd.Series) -> list:
    detector = HistoricalStressRegimeDetector()
    return detector.detect(_prices)


def stress_episodes_cached(ticker: str, prices: pd.Series) -> list:
    last_date, n_obs, content_hash = _series_cache_key(prices)
    return get_stress_episodes(ticker, last_date, n_obs, content_hash, prices)


# ─────────────────────────────────────────────
# LAYER 2 — CALIBRATED PARAMETERS (Heston, Jump-Diffusion)
# key: same as diagnostics — (ticker, last_price_date, n_observations)
# invalidated when: same as diagnostics
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def get_heston_calibration(ticker: str, last_date: str, n_obs: int, content_hash: str, _prices: pd.Series):
    return calibrate_heston_historical(_prices)


def heston_calibration_cached(ticker: str, prices: pd.Series):
    last_date, n_obs, content_hash = _series_cache_key(prices)
    return get_heston_calibration(ticker, last_date, n_obs, content_hash, prices)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def get_jump_calibration(ticker: str, last_date: str, n_obs: int, content_hash: str,
                          jump_z_threshold: float, _prices: pd.Series):
    return calibrate_jump_diffusion(_prices, z_threshold=jump_z_threshold)


def jump_calibration_cached(ticker: str, prices: pd.Series,
                             jump_z_threshold: float = DEFAULT_JUMP_Z_THRESHOLD):
    last_date, n_obs, content_hash = _series_cache_key(prices)
    return get_jump_calibration(ticker, last_date, n_obs, content_hash, jump_z_threshold, prices)


# ─────────────────────────────────────────────
# LAYER 3 — MODEL SUITABILITY
# key: same as diagnostics — NEVER keyed on scenario (Locked Decision 6)
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def get_suitability(ticker: str, last_date: str, n_obs: int, content_hash: str,
                     jump_z_threshold: float, _prices: pd.Series) -> dict:
    diag = HistoricalDiagnostics.from_prices(_prices, z_threshold=jump_z_threshold)
    return ModelSuitabilityEngine.score(diag)


def suitability_cached(ticker: str, prices: pd.Series,
                        jump_z_threshold: float = DEFAULT_JUMP_Z_THRESHOLD) -> dict:
    last_date, n_obs, content_hash = _series_cache_key(prices)
    return get_suitability(ticker, last_date, n_obs, content_hash, jump_z_threshold, prices)


# ─────────────────────────────────────────────
# LAYER 4 — ENSEMBLE WEIGHTS
# key: (ticker, last_price_date, alpha, beta, gamma)
# invalidated when: diagnostics change, OR user overrides alpha/beta/gamma
# NOTE: performance dict is passed unhashed (leading _) — it is itself the
# output of the (already-cached, out-of-sample) backtest layer, so it
# doesn't need its own separate hash key here.
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False, max_entries=64)
def get_ensemble_weights(ticker: str, last_date: str, n_obs: int, content_hash: str,
                          alpha: float, beta: float, gamma: float,
                          suitability_hash: str, performance_hash: str,
                          _suitability: dict, _performance: dict) -> dict:
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1] (got gamma={gamma})")
    models = list(_suitability.keys())
    n = len(models)
    scores = {}
    for m in models:
        perf = float(_performance.get(m, 0.0))
        suit = float(_suitability.get(m, 0.0))
        scores[m] = max(alpha * perf + beta * suit, 0.0)  # never negative weight

    total_score = sum(scores.values())
    if total_score <= 0:
        w_data = {m: 1.0 / n for m in models}
    else:
        w_data = {m: scores[m] / total_score for m in models}

    w_final = {m: gamma * w_data[m] + (1 - gamma) * (1.0 / n) for m in models}
    tw = sum(w_final.values())
    w_final = {m: v / tw for m, v in w_final.items()}  # renormalize, no hard cap

    return {"weights": w_final, "raw_scores": scores, "alpha": alpha, "beta": beta, "gamma": gamma}


def ensemble_weights_cached(ticker: str, prices: pd.Series, suitability: dict, performance: dict,
                             alpha: float, beta: float, gamma: float) -> dict:
    last_date, n_obs, content_hash = _series_cache_key(prices)
    return get_ensemble_weights(ticker, last_date, n_obs, content_hash, alpha, beta, gamma,
                                 _stable_hash(suitability), _stable_hash(performance),
                                 suitability, performance)


# ─────────────────────────────────────────────
# LAYER 5 — BASELINE SIMULATION
# key: (ticker, horizon, n_paths, seed)
# ─────────────────────────────────────────────
@st.cache_data(ttl=1800, show_spinner=False, max_entries=8)
def get_baseline_simulation(ticker: str, last_date: str, n_obs: int, content_hash: str,
                             horizon: int, n_paths: int, seed: int, run_config_hash: str,
                             _prices: pd.Series, _run_fn) -> dict:
    """_run_fn(prices, horizon, n_paths, seed) -> dict of simulation output.
    run_config_hash must cover everything else the run depends on (models,
    weights, sentiment, inflation, thresholds) — Phase A: previously a
    different sentiment/weights with same horizon+seed hit the old entry."""
    return _run_fn(_prices, horizon, n_paths, seed)


def baseline_simulation_cached(ticker: str, prices: pd.Series, horizon: int, n_paths: int,
                                seed: int, run_fn, run_config: Optional[dict] = None) -> dict:
    last_date, n_obs, content_hash = _series_cache_key(prices)
    cfg = dict(run_config or {})
    cfg.setdefault("run_fn", getattr(run_fn, "__qualname__", str(run_fn)))
    return get_baseline_simulation(ticker, last_date, n_obs, content_hash, horizon, n_paths,
                                    seed, _stable_hash(cfg), prices, run_fn)


# ─────────────────────────────────────────────
# LAYER 6 — GENERIC / STOCK-SPECIFIC STRESS SIMULATION
# key: (ticker, horizon, n_paths, seed, scenario_params_hash)
# invalidated when: scenario parameters change ONLY — does not require
# re-running diagnostics/calibration/suitability/weights.
# ─────────────────────────────────────────────
@st.cache_data(ttl=1800, show_spinner=False, max_entries=8)
def get_stress_simulation(ticker: str, last_date: str, n_obs: int, content_hash: str,
                           horizon: int, n_paths: int, seed: int,
                           scenario_hash: str, _prices: pd.Series, _scenario_params: dict,
                           _run_fn) -> dict:
    return _run_fn(_prices, horizon, n_paths, seed, _scenario_params)


def stress_simulation_cached(ticker: str, prices: pd.Series, horizon: int, n_paths: int,
                              seed: int, scenario_params: dict, run_fn,
                              run_config: Optional[dict] = None) -> dict:
    """scenario_params + run_config (models/weights/sentiment/inflation/
    thresholds) are both hashed into the key (Phase A)."""
    last_date, n_obs, content_hash = _series_cache_key(prices)
    cfg = {"scenario": scenario_params, "run_config": run_config or {},
           "run_fn": getattr(run_fn, "__qualname__", str(run_fn))}
    scenario_hash = _stable_hash(cfg)
    return get_stress_simulation(ticker, last_date, n_obs, content_hash, horizon, n_paths,
                                  seed, scenario_hash, prices, scenario_params, run_fn)


# ─────────────────────────────────────────────
# COMMON RANDOM NUMBERS (CRN)
# Baseline / Generic / Stock-Specific tracks must share the same underlying
# random draws per path index, so differences between tracks are
# attributable to the scenario mechanics, not independent noise.
# ─────────────────────────────────────────────
def make_path_rngs(seed: int, n_paths: int) -> list:
    """One independently-seeded Generator per path index, derived
    deterministically from a base seed. Use rngs[path_idx] instead of the
    global np.random state anywhere paths are simulated across tracks that
    need to be compared (Baseline vs Generic vs Stock-Specific)."""
    return [np.random.default_rng(child)
            for child in np.random.SeedSequence(seed).spawn(n_paths)]


def path_rng(seed: int, path_idx: int) -> np.random.Generator:
    """Single-path variant — avoids materializing all n_paths generators
    up front when paths are simulated in a loop."""
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(path_idx + 1)[path_idx])


# ─────────────────────────────────────────────
# SIMULATION RESOLUTION PRESETS (configurable, not hardcoded to one number)
# ─────────────────────────────────────────────
SIMULATION_PRESETS = {
    "Quick": 15_000,
    "Standard": 50_000,
    "Research": 100_000,
}
DEFAULT_SIMULATION_PRESET = "Standard"
