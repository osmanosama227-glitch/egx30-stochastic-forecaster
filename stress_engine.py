"""
stress_engine.py — Stock-Specific Stress Engine for the EGX30 Stochastic Forecaster.

Every stress parameter used here is tagged with an explicit source_type so
the UI/report can distinguish "this number came from this stock's own
crisis history" from "this number is a user-chosen scenario assumption"
(Final Correction #5 / Locked Decision 12).

Separation of concerns (do not blur this line):
    - SUITABILITY  ("is this model a good structural fit for this stock?")
      lives entirely in diagnostics.py and never changes with the scenario.
    - SCENARIO     ("how severe a shock does the user want to test?")
      is chosen here, informed by (but not overridden by) historical
      stress episodes.
    - This module combines the two. Phase B coherence rule: ONE identical
      scenario (same day / magnitude / spread / vol multiplier / decay) is
      applied to every included model, whatever its role or mechanism —
      ModelRole gates inclusion only (EXCLUDED gets nothing). Previously
      PRIMARY got the full shock and LOW_RELEVANCE 40% of it, so cross-model
      stress comparisons mostly measured the role multiplier, not the model.
      The sole mechanism-specific addition is Jump-Diffusion's extra
      Poisson jump component (lambda_stress), on top of the identical base.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import numpy as np
import pandas as pd

from egx_calendar import TRADING_DAYS_YEAR  # Phase E: single annualisation constant (EGX ~242)
from diagnostics import (
    HistoricalDiagnostics,
    StressEpisode,
    ModelRole,
    STRUCTURALLY_BASELINE_MODELS,
)

# Models with a mechanism-specific stress channel (volatility clustering,
# stochastic vol, jumps). Retained for documentation/back-compat: under the
# Phase B coherence rule this set no longer changes the shock a model gets
# (identical scenario for every included model; only Jump-Diffusion adds
# its jump component). GBM/ARIMA are STRUCTURALLY_BASELINE_MODELS in
# diagnostics.py — a role classification, not a different scenario.
MECHANISM_TARGETED_MODELS = {"GARCH", "Heston", "Jump-Diffusion",
                             "Regime-Switching"}

# Hard caps (Phase B): a stress scenario may not wipe out more than 95% of
# value, and the stressed jump intensity may not exceed 1 jump/day.
THETA_STRESS_CAP = 0.95
LAMBDA_STRESS_CAP = 1.0
# Documented fallback episode duration when no stress episode was detected:
# 21 trading days (~one trading month) over which the shock unfolds.
FALLBACK_EPISODE_DURATION_DAYS = 21


# ─────────────────────────────────────────────
# EXPLICIT STRESS PARAMETER SOURCES
# ─────────────────────────────────────────────
class StressSourceType(str, Enum):
    HISTORICAL_ESTIMATE = "HISTORICAL_ESTIMATE"   # from detected StressEpisode(s)
    QUANTILE_ESTIMATE = "QUANTILE_ESTIMATE"        # e.g. 99th pct historical vol
    SCENARIO_ASSUMPTION = "SCENARIO_ASSUMPTION"    # explicit user/scenario choice
    DOCUMENTED_MULTIPLIER = "DOCUMENTED_MULTIPLIER"  # justified fixed scalar


@dataclass
class StressParameter:
    name: str
    value: float
    source_type: StressSourceType
    note: str = ""


# ─────────────────────────────────────────────
# STOCK STRESS ENGINE
# ─────────────────────────────────────────────
class StockStressEngine:
    """Derives stock-specific stress parameters from a stock's own detected
    stress history, and exposes them with explicit sources so downstream
    consumers (simulation, UI, report.py) never have to guess where a
    number came from."""

    def __init__(self,
                 diagnostics: HistoricalDiagnostics,
                 stress_episodes: list[StressEpisode],
                 roles: dict[str, ModelRole]):
        self.diagnostics = diagnostics
        self.stress_episodes = stress_episodes or []
        self.roles = roles

    # ---- Parameter derivation -------------------------------------------------
    def derive_stress_parameters(self, scenario_severity: float = 1.0) -> dict[str, StressParameter]:
        """scenario_severity: user-chosen multiplier (1.0 = 'use the stock's
        worst detected historical episode as-is'; >1.0 = worse than
        anything historically observed; <1.0 = a milder version of it).
        Must be finite with 0 < severity <= 3 (Phase B validation).
        This is the ONE place scenario choice enters — everything it's
        multiplying is itself historically or quantile derived.

        Caps (noted in the parameter's note when they bind):
        theta_stress <= 0.95 (a scenario cannot lose more than 95%), and
        lambda_stress <= 1.0/day. episode_duration_days is the worst
        episode's duration, or a documented 21-day fallback."""
        if isinstance(scenario_severity, bool):
            raise ValueError(f"scenario_severity must be a number in (0, 3], got {scenario_severity!r}")
        try:
            severity = float(scenario_severity)
        except (TypeError, ValueError):
            raise ValueError(f"scenario_severity must be a number in (0, 3], got {scenario_severity!r}")
        if not np.isfinite(severity) or not (0.0 < severity <= 3.0):
            raise ValueError(f"scenario_severity must be finite with 0 < severity <= 3, got {severity}")
        scenario_severity = severity
        params: dict[str, StressParameter] = {}

        worst_episode = self._worst_episode()

        if worst_episode is not None:
            theta_raw = abs(worst_episode.maximum_drawdown) * scenario_severity
            theta_note = (f"Derived from worst detected stress episode "
                          f"({worst_episode.start_date} to {worst_episode.end_date}, "
                          f"drawdown={worst_episode.maximum_drawdown:.2%}).")
            theta_source = StressSourceType.HISTORICAL_ESTIMATE
            params["vol_stress_multiplier"] = StressParameter(
                name="vol_stress_multiplier",
                value=self._safe_vol_ratio(worst_episode) * scenario_severity,
                source_type=StressSourceType.HISTORICAL_ESTIMATE,
                note=f"Ratio of episode peak rolling volatility "
                     f"({worst_episode.maximum_rolling_volatility:.2%} ann.) to the stock's "
                     f"unconditional volatility ({self.diagnostics.ann_volatility:.2%} ann.).",
            )
            duration = max(worst_episode.duration, 1)
            lambda_raw = (worst_episode.extreme_return_count / duration) * scenario_severity
            lambda_note = (f"Extreme-return rate observed during the worst episode "
                           f"({worst_episode.extreme_return_count} extreme days / {duration} days).")
            lambda_source = StressSourceType.HISTORICAL_ESTIMATE
            params["episode_duration_days"] = StressParameter(
                name="episode_duration_days",
                value=float(duration),
                source_type=StressSourceType.HISTORICAL_ESTIMATE,
                note=f"Duration of the worst detected stress episode "
                     f"({worst_episode.start_date} to {worst_episode.end_date}); the "
                     f"stock-specific shock is spread over this many trading days "
                     f"(capped at the forecast horizon).",
            )
        else:
            # No historical stress episode was ever detected for this stock —
            # fall back to a quantile-based estimate off its own return
            # distribution rather than inventing a number.
            theta_raw = abs(self.diagnostics.max_drawdown) * scenario_severity
            theta_note = ("No historical stress episode detected for this stock; "
                          "using its all-time max drawdown as a quantile proxy.")
            theta_source = StressSourceType.QUANTILE_ESTIMATE
            params["vol_stress_multiplier"] = StressParameter(
                name="vol_stress_multiplier",
                value=1.5 * scenario_severity,
                source_type=StressSourceType.DOCUMENTED_MULTIPLIER,
                note="No historical episode available; documented default of 1.5x "
                     "unconditional volatility used as a placeholder stress multiplier.",
            )
            lambda_raw = max(self.diagnostics.jump_rate, 0.02) * scenario_severity
            lambda_note = ("Derived from this stock's own historical jump rate "
                           "(floored at 0.02/day since no stress episode was detected).")
            lambda_source = StressSourceType.QUANTILE_ESTIMATE
            params["episode_duration_days"] = StressParameter(
                name="episode_duration_days",
                value=float(FALLBACK_EPISODE_DURATION_DAYS),
                source_type=StressSourceType.DOCUMENTED_MULTIPLIER,
                note="No historical stress episode detected; documented fallback of "
                     f"{FALLBACK_EPISODE_DURATION_DAYS} trading days (~one trading month) "
                     "over which the stock-specific shock is spread.",
            )

        theta_value = min(theta_raw, THETA_STRESS_CAP)
        if theta_raw > THETA_STRESS_CAP:
            theta_note += (f" Capped at {THETA_STRESS_CAP:.0%} maximum loss "
                           f"(uncapped value {theta_raw:.2%} at severity {scenario_severity:g}).")
        params["theta_stress"] = StressParameter(
            name="theta_stress", value=float(theta_value),
            source_type=theta_source, note=theta_note)

        lambda_value = min(lambda_raw, LAMBDA_STRESS_CAP)
        if lambda_raw > LAMBDA_STRESS_CAP:
            lambda_note += (f" Capped at {LAMBDA_STRESS_CAP:g} jump/day "
                            f"(uncapped value {lambda_raw:.3f}/day).")
        params["lambda_stress"] = StressParameter(
            name="lambda_stress", value=float(lambda_value),
            source_type=lambda_source, note=lambda_note)

        params["scenario_severity"] = StressParameter(
            name="scenario_severity",
            value=scenario_severity,
            source_type=StressSourceType.SCENARIO_ASSUMPTION,
            note="User-selected severity multiplier applied on top of the "
                 "historically/quantile-derived base parameters above.",
        )
        return params

    def _worst_episode(self) -> Optional[StressEpisode]:
        if not self.stress_episodes:
            return None
        return max(self.stress_episodes, key=lambda e: e.stress_score)

    def _safe_vol_ratio(self, episode: StressEpisode) -> float:
        base_vol = max(self.diagnostics.ann_volatility, 1e-6)
        return max(episode.maximum_rolling_volatility / base_vol, 1.0)

    # ---- Shock-config construction ---------------------------------------------
    def build_shock_configs(self, model_name: str, params: dict[str, StressParameter],
                             horizon: int) -> list[dict]:
        """Translates derived StressParameters into the shock_configs format
        consumed by common.apply_shocks().

        Phase B coherence: every included model gets ONE IDENTICAL scenario
        — same day, magnitude, spread, volatility multiplier and decay —
        regardless of ModelRole or mechanism. Role gates inclusion only:
        EXCLUDED -> []. (Previously PRIMARY received the full shock,
        LOW_RELEVANCE 40% of it and GBM a capped vol multiplier, so models
        were never stress-tested on the same event.)

        The scenario: starting day 1, a total log shift of
        magnitude = log(1 - theta_capped) spread evenly over
        spread_days = min(episode_duration_days, horizon) days, so the
        deterministic terminal impact is exactly -theta (not the old
        exp(-theta)-1, which understated an 80% drawdown as -55%).
        Volatility multiplier = vol_stress_multiplier, decaying over
        min(21, horizon) days.

        Sole mechanism addition: Jump-Diffusion also receives extra Poisson
        jumps at jump_lambda = lambda_stress (capped 1/day) with
        jump_mu = -0.5*sigma_daily and jump_sigma = sigma_daily, where
        sigma_daily = ann_volatility/sqrt(TRADING_DAYS_YEAR). Justification: the
        deterministic spread already delivers the full -theta drawdown, so
        the jump component must add crisis tail dispersion / occasional
        extra legs down WITHOUT re-imposing the whole drawdown a second
        time — hence a modest half-daily-sigma mean with one daily sigma of
        dispersion per jump, rather than a large fixed crash size."""
        role = self.roles.get(model_name, ModelRole.LOW_RELEVANCE)
        if role == ModelRole.EXCLUDED:
            return []
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        theta = float(np.clip(params["theta_stress"].value, 0.0, THETA_STRESS_CAP))
        vol_mult = float(params["vol_stress_multiplier"].value)
        duration_param = params.get("episode_duration_days")
        episode_days = (float(duration_param.value) if duration_param is not None
                        else float(FALLBACK_EPISODE_DURATION_DAYS))
        spread_days = max(1, min(int(round(episode_days)), horizon))

        config = {
            "day": 1,
            "magnitude": float(np.log1p(-theta)),  # log(1-theta): terminal impact -theta
            "spread_days": int(spread_days),
            "volatility_multiplier": vol_mult,
            "decay_days": int(min(21, horizon)),
        }

        if model_name == "Jump-Diffusion":
            sigma_daily = float(self.diagnostics.ann_volatility) / np.sqrt(TRADING_DAYS_YEAR)
            lambda_param = params.get("lambda_stress")
            jump_lambda = (float(lambda_param.value) if lambda_param is not None else 0.0)
            config = {
                **config,
                "jump_lambda": float(np.clip(jump_lambda, 0.0, LAMBDA_STRESS_CAP)),
                "jump_mu": float(-0.5 * sigma_daily),
                "jump_sigma": float(sigma_daily),
            }
        return [config]

# ─────────────────────────────────────────────
# THREE-TRACK MONTE CARLO ORCHESTRATOR
# ─────────────────────────────────────────────
# Generic (non-stock-specific) documented scenario — the middle track, so
# users can see "an arbitrary but defensible generic shock" vs. "this
# stock's own historical worst case". Phase B: it is no longer a flat -20%
# log shock for every stock/horizon (that was a ~1-sigma event for a
# volatile EGX name over a long horizon and a ~6-sigma event for a calm
# name over a short one). It is now a 2.5-sigma horizon-scaled move:
#     magnitude_log = -k_sigma * sigma_daily * sqrt(horizon),
#     sigma_daily = ann_volatility / sqrt(TRADING_DAYS_YEAR),
# capped at a 95% total loss, spread over up to 10 trading days
# (two trading weeks — a generic shock unfolds, it is not an overnight
# gap), volatility multiplier 1.5 decaying over up to 21 days, day 1,
# identical for every included model.
GENERIC_SCENARIO_SHOCK = {
    "day": 1,
    "k_sigma": 2.5,
    "formula": "magnitude_log = max(-k_sigma * (ann_volatility/sqrt(TRADING_DAYS_YEAR)) * sqrt(horizon), log(0.05))",
    "max_loss_fraction": 0.95,
    "spread_days_cap": 10,          # spread_days = min(10, horizon)
    "volatility_multiplier": 1.5,
    "decay_days": 21,               # applied as min(21, horizon)
    "legacy_note": "Supersedes the pre-Phase-B flat magnitude=-0.20 log shock "
                   "at day_fraction=0.25 of the horizon; no fixed 'magnitude' "
                   "key exists any more because the size depends on the "
                   "stock's volatility and the horizon.",
}


def _generic_shock_config(diagnostics: HistoricalDiagnostics, horizon: int) -> tuple[dict, str]:
    """Builds the (single, identical-for-all-models) generic shock config
    and a human-readable note with the actual numbers used."""
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    sigma_daily = float(diagnostics.ann_volatility) / np.sqrt(TRADING_DAYS_YEAR)
    uncapped = -GENERIC_SCENARIO_SHOCK["k_sigma"] * sigma_daily * np.sqrt(horizon)
    magnitude = max(uncapped, float(np.log(1.0 - GENERIC_SCENARIO_SHOCK["max_loss_fraction"])))
    config = {
        "day": GENERIC_SCENARIO_SHOCK["day"],
        "magnitude": float(magnitude),
        "spread_days": int(min(GENERIC_SCENARIO_SHOCK["spread_days_cap"], horizon)),
        "volatility_multiplier": GENERIC_SCENARIO_SHOCK["volatility_multiplier"],
        "decay_days": int(min(GENERIC_SCENARIO_SHOCK["decay_days"], horizon)),
    }
    cap_note = " (capped at 95% total loss)" if magnitude > uncapped else ""
    note = (f"Generic scenario: {GENERIC_SCENARIO_SHOCK['k_sigma']:g}-sigma horizon-scaled "
            f"shock, magnitude_log = -{GENERIC_SCENARIO_SHOCK['k_sigma']:g} * sigma_daily "
            f"({sigma_daily:.4f}) * sqrt(horizon={horizon}) = {magnitude:.4f} "
            f"({(np.exp(magnitude) - 1) * 100:+.1f}% price impact){cap_note}, spread over "
            f"{config['spread_days']} day(s) from day 1, volatility x"
            f"{config['volatility_multiplier']:g} decaying over {config['decay_days']} day(s); "
            f"identical for every included model.")
    return config, note


def _es95_loss_pct(result: dict, s0: float) -> float:
    """Terminal expected shortfall at 95%, as a loss % of S0 (positive =
    loss). Prefers result['terminal_es95_loss_pct'] when the summariser
    provides it; otherwise computes it from the stored paths' terminal
    values (mean of the worst 5% vs S0 — note _summarize stores at most
    100 paths, so the fallback is a coarse estimate), and finally falls
    back to the terminal p5 (a VaR-style approximation)."""
    es = result.get("terminal_es95_loss_pct") if isinstance(result, dict) else None
    if es is not None and np.isfinite(es):
        return float(es)
    paths = result.get("paths") if isinstance(result, dict) else None
    if paths is not None and len(paths) and s0 > 0:
        terminal = np.asarray(paths, dtype=float)[-1, :]
        terminal = terminal[np.isfinite(terminal)]
        if len(terminal):
            cutoff = np.percentile(terminal, 5)
            worst = terminal[terminal <= cutoff]
            return float((1.0 - worst.mean() / s0) * 100.0)
    p5 = result.get("p5") if isinstance(result, dict) else None
    if p5 is not None and len(p5) and s0 > 0:
        return float((1.0 - float(np.asarray(p5)[-1]) / s0) * 100.0)
    return float("nan")


def run_stressed_simulation(
    ticker: str,
    prices: pd.Series,
    horizon: int,
    n_paths: int,
    seed: int,
    model_runners: dict[str, Callable],
    roles: dict[str, ModelRole],
    stress_engine: StockStressEngine,
    inflation_daily: float = 0.0,
    user_sentiment: float = 0.0,
    scenario_severity: float = 1.0,
) -> dict:
    """Runs the three-track Monte Carlo:
        - Baseline:       no shock at all (shock_configs=[])
        - Generic:        documented 2.5-sigma horizon-scaled shock
                          (see GENERIC_SCENARIO_SHOCK), identical per model
        - Stock-Specific: parameters derived from this stock's own detected
                           stress history; ONE identical scenario for every
                           included model (role gates inclusion only;
                           Jump-Diffusion additionally gets its jump
                           component). See build_shock_configs.

    Results additionally carry (Phase B):
        - "expected_shortfall": {track: {model: terminal ES95 loss %}}
        - "shock_configs_used": {track: {model: [config, ...]}} — exactly
          what each model was fed, for transparency/testing
        - "generic_scenario_note": the generic formula with numbers filled in

    model_runners: {model_name: fn(prices, horizon, n_paths, inflation_daily,
                                    user_sentiment, shock_configs) -> (result_dict, regime)}
                    — i.e. common.run_gbm / run_garch / run_heston / etc.

    NOTE on randomness (Common Random Numbers): common.py's run_* functions
    accept an optional `rng=` parameter — an np.random.Generator. This
    function creates a FRESH Generator seeded with the same `seed` for each
    of the three tracks per model, so Baseline/Generic/Stock-Specific
    consume the identical underlying random sequence up to the point where
    the shock itself diverges them. Models whose run_* function doesn't
    accept `rng` (a stale/legacy runner) fall back to global np.random.
    """
    # Validate severity (and derive params) BEFORE running anything.
    stock_specific_params = stress_engine.derive_stress_parameters(scenario_severity)
    generic_config, generic_note = _generic_shock_config(stress_engine.diagnostics, horizon)

    active_models = [m for m, r in roles.items() if r != ModelRole.EXCLUDED and m in model_runners]
    s0 = float(prices.iloc[-1]) if len(prices) else float("nan")

    tracks = ("baseline", "generic", "stock_specific")
    results = {"baseline": {}, "generic": {}, "stock_specific": {}, "regimes": {},
               "expected_shortfall": {t: {} for t in tracks},
               "shock_configs_used": {t: {} for t in tracks},
               "generic_scenario_note": generic_note}

    for model_name in active_models:
        runner = model_runners[model_name]

        def _call(shock_configs, track_seed=seed):
            rng = np.random.default_rng(track_seed)
            try:
                return runner(prices, horizon, n_paths, inflation_daily, user_sentiment,
                              shock_configs, rng=rng)
            except TypeError:
                # Legacy runner without an rng= parameter — fall back to
                # global np.random (loses CRN guarantee for this model only).
                np.random.seed(track_seed)
                return runner(prices, horizon, n_paths, inflation_daily, user_sentiment, shock_configs)

        configs_by_track = {
            "baseline": [],
            "generic": [dict(generic_config)],
            "stock_specific": stress_engine.build_shock_configs(
                model_name, stock_specific_params, horizon),
        }
        for track in tracks:
            configs = configs_by_track[track]
            result, regime = _call(configs)
            results[track][model_name] = result
            if track == "baseline":
                results["regimes"][model_name] = regime
            results["shock_configs_used"][track][model_name] = [dict(c) for c in configs]
            results["expected_shortfall"][track][model_name] = _es95_loss_pct(result, s0)

    results["stress_parameters"] = stock_specific_params
    results["active_models"] = active_models
    return results
