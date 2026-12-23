"""
diagnostics.py — Historical Characteristics Engine, Model Suitability Engine,
and Historical Stress Regime Detector for the EGX30 Stochastic Forecaster.

This module is READ-ONLY with respect to the user's current scenario choice:
everything here is derived strictly from a stock's own historical price
series. Nothing in this file should ever take a "stress scenario" as input —
that separation (Suitability vs Scenario) is a core design constraint from
implementation_plan_v5_final.md (Locked Decision 6).

Public API:
    HistoricalDiagnostics.from_prices(prices)   -> HistoricalDiagnostics
    HistoricalStressRegimeDetector.detect(prices) -> list[StressEpisode]
    ModelSuitabilityEngine.score(diagnostics)   -> dict[str, float]        (0-100)
    ModelRoleClassifier.classify(suitability, performance, calibration)   -> dict[str, ModelRole]
    calibrate_heston_historical(prices)         -> HestonParams | CalibrationFailure
    calibrate_jump_diffusion(prices, z_threshold=DEFAULT_JUMP_Z_THRESHOLD) -> JumpParams
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from egx_calendar import TRADING_DAYS_YEAR  # Phase E: single annualisation constant (EGX ~242)


# ─────────────────────────────────────────────
# CONFIGURABLE DEFAULTS (Advanced / Research settings)
# ─────────────────────────────────────────────
DEFAULT_JUMP_Z_THRESHOLD = 3.5   # robust MAD-based jump-detection threshold
MIN_STRESS_DURATION_DAYS = 5     # persistence floor for stress episodes
STRESS_EPISODE_MERGE_GAP_DAYS = 3  # nearby stress windows within this gap get merged
HESTON_VARIANCE_WINDOW = 21      # rolling window for realized-variance proxy


# ─────────────────────────────────────────────
# MODEL ROLES
# ─────────────────────────────────────────────
class ModelRole(str, Enum):
    PRIMARY = "PRIMARY"
    SUPPORTING = "SUPPORTING"
    BASELINE = "BASELINE"
    LOW_RELEVANCE = "LOW RELEVANCE"
    EXCLUDED = "EXCLUDED"


# Models that structurally cannot represent mechanism-specific stress
# (volatility clustering, stochastic vol, jumps). They stay in the ensemble
# as BASELINE/reference models — see Locked Decision 11.
STRUCTURALLY_BASELINE_MODELS = {"GBM", "ARIMA"}


# ─────────────────────────────────────────────
# 1. HISTORICAL DIAGNOSTICS
# ─────────────────────────────────────────────
@dataclass
class HistoricalDiagnostics:
    """Read-only historical fingerprint of a single stock's return series.
    Everything here is computed once from price history and does NOT change
    with the user's stress-scenario selection."""

    n_obs: int
    ann_volatility: float
    autocorr_lag1: float
    skewness: float
    excess_kurtosis: float
    tail_ratio: float                 # 99th pct |return| / 95th pct |return|
    jump_count: int
    jump_rate: float                  # jumps per trading day
    jump_z_threshold: float
    leverage_corr: float              # corr(r_t, mean r^2 over t+1..t+21) — negative = leverage effect
    max_drawdown: float
    vol_of_vol: float                 # std (over time) of annualised rolling 21d vol;
                                      # units are annualised-vol points (0.20 = 20pp),
                                      # NOT variance units (Phase B redefinition)
    squared_autocorr_lag1: float = 0.0  # lag-1 autocorr of squared demeaned returns
                                      # (ARCH/vol-clustering effect); default keeps
                                      # older positional constructions working

    @staticmethod
    def from_prices(prices: pd.Series, z_threshold: float = DEFAULT_JUMP_Z_THRESHOLD) -> "HistoricalDiagnostics":
        lr = np.log(prices / prices.shift(1)).dropna()
        n = len(lr)

        ann_vol = float(lr.std() * np.sqrt(TRADING_DAYS_YEAR)) if n > 1 else 0.0

        autocorr1 = float(lr.autocorr(lag=1)) if n > 2 else 0.0
        if np.isnan(autocorr1):
            autocorr1 = 0.0

        # --- ARCH effect: lag-1 autocorrelation of squared demeaned returns.
        # This (not raw-return autocorr) is what GARCH actually models:
        # big moves following big moves regardless of sign.
        if n > 2:
            sq_demeaned = (lr - lr.mean()) ** 2
            squared_autocorr1 = float(sq_demeaned.autocorr(lag=1))
            if not np.isfinite(squared_autocorr1):
                squared_autocorr1 = 0.0
        else:
            squared_autocorr1 = 0.0

        skew = float(lr.skew()) if n > 2 else 0.0
        kurt = float(lr.kurtosis()) if n > 2 else 0.0  # pandas kurtosis() is already excess

        if n > 20:
            abs_r = lr.abs()
            p99 = abs_r.quantile(0.99)
            p95 = abs_r.quantile(0.95)
            tail_ratio = float(p99 / p95) if p95 > 1e-12 else 1.0
        else:
            tail_ratio = 1.0

        # --- Robust MAD-based jump detection (replaces legacy fixed 2.5sigma) ---
        jump_mask = _mad_jump_mask(lr, z_threshold)
        jump_count = int(jump_mask.sum())
        jump_rate = float(jump_count / n) if n > 0 else 0.0

        # --- Leverage effect: corr(r_t, realised variance over t+1..t+21) ---
        # The forward window must EXCLUDE day t itself (Phase B fix: the old
        # shift(-1) of a trailing 21d mean covered t-19..t+1, so r_t was
        # inside its own "forward" variance, mechanically biasing the
        # correlation positive). Index check: rolling(21).mean() at position
        # i averages squared returns i-20..i, so the value covering
        # t+1..t+21 sits at position t+21; shift(-21) aligns it back to t.
        if n > HESTON_VARIANCE_WINDOW + 5:
            realized_var = (lr ** 2).rolling(HESTON_VARIANCE_WINDOW).mean()
            forward_var = realized_var.shift(-HESTON_VARIANCE_WINDOW)
            lev = pd.concat([lr, forward_var], axis=1).dropna()
            leverage_corr = float(lev.iloc[:, 0].corr(lev.iloc[:, 1])) if len(lev) > 5 else 0.0
            if np.isnan(leverage_corr):
                leverage_corr = 0.0
            # vol_of_vol (Phase B units): std over time of the ANNUALISED
            # rolling 21d volatility, i.e. in annualised-vol points
            # (0.20 means rolling ann. vol typically swings ±20pp around its
            # mean). Previously this was the std of daily realised VARIANCE
            # (~1e-4 scale), which made suitability weights uninterpretable.
            rolling_ann_vol = lr.rolling(HESTON_VARIANCE_WINDOW).std() * np.sqrt(TRADING_DAYS_YEAR)
            vol_of_vol = float(rolling_ann_vol.dropna().std())
            if not np.isfinite(vol_of_vol):
                vol_of_vol = 0.0
        else:
            leverage_corr = 0.0
            vol_of_vol = 0.0

        # --- Max drawdown over the full available history ---
        cum = prices / prices.iloc[0]
        running_max = cum.cummax()
        drawdown = (cum - running_max) / running_max
        max_dd = float(drawdown.min()) if len(drawdown) else 0.0

        return HistoricalDiagnostics(
            n_obs=n,
            ann_volatility=ann_vol,
            autocorr_lag1=autocorr1,
            skewness=skew,
            excess_kurtosis=kurt,
            tail_ratio=tail_ratio,
            jump_count=jump_count,
            jump_rate=jump_rate,
            jump_z_threshold=z_threshold,
            leverage_corr=leverage_corr,
            max_drawdown=max_dd,
            vol_of_vol=vol_of_vol,
            squared_autocorr_lag1=squared_autocorr1,
        )


def _mad_jump_mask(log_returns: pd.Series, z_threshold: float) -> pd.Series:
    """Robust MAD-based jump detection with LOCAL-vol standardisation
    (Phase B). Replaces both the legacy fixed-2.5-sigma heuristic and the
    Phase A single global MAD scale: with one global sigma, a merely
    normal day inside a high-vol regime is flagged as a "jump" while a
    genuine jump in a calm regime is missed.

        z_t = (r_t - median_local) / max(sigma_local, floor)

    where median_local / sigma_local are the median and 1.4826*MAD of the
    trailing 63 trading days ENDING THE DAY BEFORE t (shift(1), so day t
    never contaminates its own scale estimate). Early observations without
    20 trailing days, and short series generally, fall back to the global
    median/MAD. `floor` = 25% of the global robust sigma stops a near-flat
    local window from flagging trivial moves. Threshold semantics are
    unchanged: |z| > z_threshold (default 3.5) is a jump."""
    if len(log_returns) < 10:
        return pd.Series(False, index=log_returns.index)
    median = log_returns.median()
    mad = (log_returns - median).abs().median()
    if mad < 1e-12:
        # Degenerate/near-flat series — fall back to std-based z-score so we
        # don't divide by ~zero and flag everything as a jump.
        std = log_returns.std()
        if std < 1e-12:
            return pd.Series(False, index=log_returns.index)
        z = (log_returns - log_returns.mean()) / std
        return z.abs() > z_threshold

    global_sigma = 1.4826 * mad
    window = 63
    local_median = (log_returns.rolling(window, min_periods=20).median()
                    .shift(1).fillna(median))
    local_mad = (log_returns.rolling(window, min_periods=20)
                 .apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)
                 .shift(1))
    local_sigma = (1.4826 * local_mad).fillna(global_sigma)
    floor = 0.25 * global_sigma
    z = (log_returns - local_median) / np.maximum(local_sigma, floor)
    return z.abs() > z_threshold


# ─────────────────────────────────────────────
# 2. HISTORICAL STRESS REGIME DETECTOR
# ─────────────────────────────────────────────
@dataclass
class StressEpisode:
    start_date: str
    end_date: str
    duration: int
    maximum_drawdown: float
    maximum_rolling_volatility: float
    extreme_return_count: int
    stress_score: float
    detection_reason: str


class HistoricalStressRegimeDetector:
    """Detects historical stress periods for a single stock.

    Design (Final Correction #3): a day only counts as "stressed" if a
    Primary Signal (high rolling vol OR severe drawdown) is confirmed by a
    Confirmation signal (extreme-return clustering OR persistent elevated
    vol OR persistent drawdown). A single isolated bad day is rejected by
    the MIN_STRESS_DURATION_DAYS persistence floor. Nearby stress windows
    are merged so one continuous crisis isn't reported as several episodes.
    """

    def __init__(self,
                 min_duration: int = MIN_STRESS_DURATION_DAYS,
                 merge_gap: int = STRESS_EPISODE_MERGE_GAP_DAYS,
                 vol_window: int = 21,
                 vol_quantile: float = 0.90,
                 drawdown_threshold: float = -0.15,
                 extreme_return_z: float = 2.0):
        self.min_duration = min_duration
        self.merge_gap = merge_gap
        self.vol_window = vol_window
        self.vol_quantile = vol_quantile
        self.drawdown_threshold = drawdown_threshold
        self.extreme_return_z = extreme_return_z

    def detect(self, prices: pd.Series) -> list[StressEpisode]:
        lr = np.log(prices / prices.shift(1)).dropna()
        n = len(lr)
        if n < self.vol_window + self.min_duration:
            return []

        rolling_vol = lr.rolling(self.vol_window).std() * np.sqrt(TRADING_DAYS_YEAR)
        vol_thresh = rolling_vol.quantile(self.vol_quantile)

        cum = prices / prices.iloc[0]
        running_max = cum.cummax()
        drawdown = (cum - running_max) / running_max
        drawdown = drawdown.reindex(lr.index)

        mu, sigma = lr.mean(), lr.std()
        sigma = max(float(sigma), 1e-8)
        z_returns = (lr - mu) / sigma
        extreme_mask = z_returns.abs() > self.extreme_return_z

        # --- Primary signal ---
        primary = (rolling_vol > vol_thresh) | (drawdown < self.drawdown_threshold)

        # --- Confirmation signal ---
        extreme_cluster = extreme_mask.rolling(5).sum() >= 2   # >=2 extreme returns in a 5-day window
        persistent_vol = rolling_vol.rolling(self.min_duration).apply(
            lambda w: float(np.all(w > vol_thresh)) if not np.isnan(w).any() else 0.0, raw=True
        ).fillna(0).astype(bool)
        persistent_dd = drawdown.rolling(self.min_duration).apply(
            lambda w: float(np.all(w < self.drawdown_threshold)) if not np.isnan(w).any() else 0.0, raw=True
        ).fillna(0).astype(bool)
        confirmation = extreme_cluster.reindex(lr.index).fillna(False) | persistent_vol | persistent_dd

        stressed = (primary & confirmation).fillna(False)

        episodes = self._extract_episodes(stressed, lr, rolling_vol, drawdown, extreme_mask)
        episodes = self._merge_nearby(episodes)
        # Persistence floor: drop anything shorter than min_duration after merging
        episodes = [e for e in episodes if e.duration >= self.min_duration]
        return episodes

    def _extract_episodes(self, stressed, lr, rolling_vol, drawdown, extreme_mask) -> list[StressEpisode]:
        episodes = []
        in_episode = False
        start_idx = None
        for i, (date, is_stressed) in enumerate(stressed.items()):
            if is_stressed and not in_episode:
                in_episode = True
                start_idx = i
            elif not is_stressed and in_episode:
                episodes.append(self._build_episode(stressed, lr, rolling_vol, drawdown, extreme_mask, start_idx, i - 1))
                in_episode = False
        if in_episode:
            episodes.append(self._build_episode(stressed, lr, rolling_vol, drawdown, extreme_mask, start_idx, len(stressed) - 1))
        return episodes

    @staticmethod
    def _build_episode(stressed, lr, rolling_vol, drawdown, extreme_mask, start_idx, end_idx) -> StressEpisode:
        idx = stressed.index[start_idx:end_idx + 1]
        max_dd = float(drawdown.loc[idx].min())
        max_vol = float(rolling_vol.loc[idx].max())
        extreme_count = int(extreme_mask.loc[idx].sum())
        duration = len(idx)

        reasons = []
        if max_dd < -0.15:
            reasons.append("severe drawdown")
        if max_vol > 0:
            reasons.append("elevated rolling volatility")
        if extreme_count >= 2:
            reasons.append("clustered extreme returns")
        reason = " + ".join(reasons) if reasons else "composite stress signal"

        # Simple 0-100 stress score blending normalized drawdown & vol & extremes
        score = min(100.0, (abs(max_dd) * 150) + (extreme_count * 10) + (duration * 1.5))

        return StressEpisode(
            start_date=str(idx[0].date()) if hasattr(idx[0], "date") else str(idx[0]),
            end_date=str(idx[-1].date()) if hasattr(idx[-1], "date") else str(idx[-1]),
            duration=duration,
            maximum_drawdown=max_dd,
            maximum_rolling_volatility=max_vol,
            extreme_return_count=extreme_count,
            stress_score=round(score, 2),
            detection_reason=reason,
        )

    def _merge_nearby(self, episodes: list[StressEpisode]) -> list[StressEpisode]:
        if len(episodes) <= 1:
            return episodes
        merged = [episodes[0]]
        for ep in episodes[1:]:
            prev = merged[-1]
            gap = (pd.Timestamp(ep.start_date) - pd.Timestamp(prev.end_date)).days
            if gap <= self.merge_gap:
                merged[-1] = StressEpisode(
                    start_date=prev.start_date,
                    end_date=ep.end_date,
                    duration=prev.duration + ep.duration,
                    maximum_drawdown=min(prev.maximum_drawdown, ep.maximum_drawdown),
                    maximum_rolling_volatility=max(prev.maximum_rolling_volatility, ep.maximum_rolling_volatility),
                    extreme_return_count=prev.extreme_return_count + ep.extreme_return_count,
                    stress_score=round(max(prev.stress_score, ep.stress_score), 2),
                    detection_reason=f"{prev.detection_reason}; merged with {ep.detection_reason}",
                )
            else:
                merged.append(ep)
        return merged


# ─────────────────────────────────────────────
# 3. MODEL SUITABILITY ENGINE
# ─────────────────────────────────────────────
ALL_MODELS = ["GBM", "GARCH", "Jump-Diffusion", "ARIMA", "Heston",
              "Regime-Switching"]


class ModelSuitabilityEngine:
    """Evidence-based 0-100 suitability score per model, derived purely from
    a stock's HistoricalDiagnostics. Scores are NEVER forced to zero — a
    model that looks like a poor fit still gets a low (not zero) score, so
    downstream role classification (not this engine) decides exclusion."""

    @staticmethod
    def score(diag: HistoricalDiagnostics) -> dict:
        scores = {}

        # GBM: suits low-autocorrelation, low-kurtosis, low-jump series
        # (i.e. closest to true geometric Brownian motion).
        gbm = 70.0
        gbm -= min(30.0, abs(diag.autocorr_lag1) * 100)
        gbm -= min(20.0, max(0.0, diag.excess_kurtosis - 1.0) * 4)
        gbm -= min(20.0, diag.jump_rate * 500)
        scores["GBM"] = _clip_score(gbm)

        # GARCH: suits series with volatility clustering. Phase B evidence,
        # in interpretable units: squared-return autocorr (the ARCH effect
        # GARCH literally models; ~0 for iid, 0.1-0.3 for clustered EGX
        # names), vol_of_vol in annualised-vol points (typical EGX
        # 0.10-0.30, so x100 gives 10-25 capped points), plus fat tails.
        # getattr: diagnostics objects built before Phase B lack the field.
        sq_ac = getattr(diag, "squared_autocorr_lag1", 0.0) or 0.0
        garch = 30.0  # base 30: iid series score ~35, clustered ~70-85
        garch += min(35.0, max(0.0, sq_ac) * 150)
        garch += min(25.0, max(0.0, diag.vol_of_vol) * 100)
        garch += min(15.0, max(0.0, diag.excess_kurtosis) * 3)
        scores["GARCH"] = _clip_score(garch)

        # Jump-Diffusion: suits series with a meaningful jump rate / fat tails.
        jd = 30.0
        jd += min(40.0, diag.jump_rate * 1500)
        jd += min(30.0, diag.tail_ratio * 10)
        scores["Jump-Diffusion"] = _clip_score(jd)

        # ARIMA: suits series with meaningful short-term autocorrelation
        # (something for the AR/MA terms to actually capture).
        arima = 35.0
        arima += min(50.0, abs(diag.autocorr_lag1) * 250)
        scores["ARIMA"] = _clip_score(arima)

        # Heston: suits series with a clear leverage effect (negative
        # corr(r_t, forward realised variance t+1..t+21)) plus non-trivial
        # vol-of-vol — now in annualised-vol points (Phase B), so x100
        # capped at 25, same scale as the GARCH term above.
        heston = 35.0
        heston += min(35.0, max(0.0, -diag.leverage_corr) * 100)
        heston += min(25.0, max(0.0, diag.vol_of_vol) * 100)
        scores["Heston"] = _clip_score(heston)

        # Regime-Switching (Phase D): suits series whose volatility
        # clearly clusters into calm/turbulent states — squared-return
        # autocorr + vol-of-vol + fat tails. Simple documented score;
        # estimation instability on short samples is handled by the
        # model's own >=250-obs requirement + flagged fallback.
        ms = 30.0
        ms += min(25.0, max(0.0, sq_ac) * 120)
        ms += min(25.0, max(0.0, diag.vol_of_vol) * 100)
        ms += min(15.0, max(0.0, diag.excess_kurtosis) * 3)
        scores["Regime-Switching"] = _clip_score(ms)

        return scores


def _clip_score(x: float) -> float:
    # Floor at 5 (never zero) so a model is never fully starved by suitability
    # alone — exclusion is a ModelRoleClassifier decision, not a suitability one.
    return round(float(np.clip(x, 5.0, 100.0)), 2)


# ─────────────────────────────────────────────
# 4. MODEL ROLE CLASSIFIER
# ─────────────────────────────────────────────
class ModelRoleClassifier:
    """Assigns a qualitative ModelRole per model from Suitability +
    out-of-sample Performance + Calibration Quality. Roles gate participation
    in mechanism-specific stress testing; they are NOT the ensemble weights
    themselves (those come from Score_i = alpha*Performance + beta*Suitability,
    shrunk by gamma — see common.py / stress_engine.py)."""

    @staticmethod
    def classify(suitability: dict,
                 performance: dict,
                 calibration_ok: Optional[dict] = None) -> dict:
        """Phase B recalibration: realistic out-of-sample performance scores
        (50 + 250*skill vs Naive) land around 40-65 and suitability around
        50-85, so the old PRIMARY>=70 was nearly unreachable (it needed e.g.
        s=85 AND p=55+ with no margin, typically s=p=70). Thresholds are
        now PRIMARY>=62, SUPPORTING>=50, LOW_RELEVANCE below that (the >=35
        band is documented for symmetry; score alone never EXCLUDEs).
        E.g. s=75, p=55 -> combined 65 -> PRIMARY.

        Unknown performance (model missing from `performance`, or None/NaN —
        e.g. backtest returned {} because Naive was unavailable) is NOT
        treated as p=0: combined falls back to suitability alone, so a
        structurally apt model is not demoted for missing evidence."""
        calibration_ok = calibration_ok or {}
        performance = performance or {}
        roles = {}
        for model in suitability:
            if model in STRUCTURALLY_BASELINE_MODELS:
                # GBM/ARIMA are always BASELINE for stress purposes, regardless
                # of score — they don't structurally model the stress
                # mechanisms (Locked Decision 11). They can still be strong
                # ensemble contributors via Score_i.
                roles[model] = ModelRole.BASELINE
                continue

            if calibration_ok.get(model) is False:
                roles[model] = ModelRole.EXCLUDED
                continue

            s = suitability.get(model, 0.0)
            if s is None or not np.isfinite(s):
                s = 0.0
            p = performance.get(model, None)  # expected 0-100, out-of-sample based
            if p is None or not np.isfinite(p):
                combined = float(s)  # performance unknown -> suitability only
            else:
                combined = 0.5 * s + 0.5 * p

            if combined >= 62:
                roles[model] = ModelRole.PRIMARY
            elif combined >= 50:
                roles[model] = ModelRole.SUPPORTING
            else:
                # Includes the documented >=35 LOW band and anything below:
                # never auto-EXCLUDED on score alone.
                roles[model] = ModelRole.LOW_RELEVANCE
        return roles


# ─────────────────────────────────────────────
# 5. HISTORICAL CALIBRATION — HESTON
# ─────────────────────────────────────────────
@dataclass
class HestonParams:
    kappa: float   # mean-reversion speed PER TRADING DAY
    theta: float   # long-run DAILY variance
    xi: float      # vol-of-vol per sqrt(day)
    rho: float
    v0: float      # current DAILY variance
    dt: float = field(default=1.0)  # one step = 1 trading day (daily units)
    status: str = "OK"


class CalibrationFailure(Exception):
    """Raised (and caught by the caller) when historical calibration cannot
    produce a value that satisfies the model's constraints. Per Locked
    Decision 2 / Final Correction #2, no fabricated fallback value is ever
    returned in its place — the caller must handle 'CALIBRATION FAILED'
    explicitly (typically by dropping the model's role)."""
    pass


def calibrate_heston_historical(prices: pd.Series) -> "HestonParams | dict":
    """Historically Estimated Heston in DAILY units (Phase A): kappa per
    trading day, theta/v0 daily variance, xi per sqrt(day), dt=1 day —
    consistent with common._run_heston_core. (Before Phase A kappa was
    annualised x252 while theta/v0 stayed daily.) Uses a 21-day rolling
    realized-variance proxy. On failure returns a dict
    {'status': 'CALIBRATION FAILED', 'reason': ...} rather than fabricating
    parameters. xi is capped to satisfy the Feller condition
    2*kappa*theta > xi^2, with the cap noted in status."""
    lr = np.log(prices / prices.shift(1)).dropna()
    if len(lr) < HESTON_VARIANCE_WINDOW + 30:
        return {"status": "CALIBRATION FAILED", "reason": "insufficient history for variance proxy"}

    realized_var = (lr ** 2).rolling(HESTON_VARIANCE_WINDOW).mean().dropna()
    if len(realized_var) < 30:
        return {"status": "CALIBRATION FAILED", "reason": "insufficient rolling-variance observations"}

    v0 = float(realized_var.iloc[-1])
    theta = float(lr.var())

    # kappa: mean-reversion speed, estimated via AR(1) fit on the variance
    # proxy: v_t = v_{t-1} + kappa*(theta - v_{t-1}) + noise  =>  kappa from
    # regressing (v_t - v_{t-1}) on (theta - v_{t-1}).
    dv = realized_var.diff().dropna()
    mean_revert_gap = (theta - realized_var.shift(1)).dropna()
    aligned = pd.concat([dv, mean_revert_gap], axis=1).dropna()
    aligned.columns = ["dv", "gap"]
    if len(aligned) > 10 and aligned["gap"].var() > 1e-14:
        kappa_daily = float(np.cov(aligned["dv"], aligned["gap"])[0, 1] / aligned["gap"].var())
        kappa = kappa_daily  # per trading day (daily units)
    else:
        kappa = np.nan

    # dv ≈ xi*sqrt(v)*z (z ~ N(0,1) per day) => xi ≈ std(diff(v))/sqrt(theta)
    xi = (float(realized_var.diff().dropna().std() / np.sqrt(theta))
          if len(realized_var) > 5 and theta > 0 else np.nan)

    # rho: correlation between daily return and the change in realized variance
    ret_aligned = lr.reindex(realized_var.diff().dropna().index)
    if len(ret_aligned.dropna()) > 10:
        rho = float(np.corrcoef(ret_aligned.dropna(), realized_var.diff().dropna().reindex(ret_aligned.dropna().index))[0, 1])
    else:
        rho = np.nan

    # --- Constraint check: kappa>0, theta>0, xi>=0, -1<=rho<=1, v0>=0 ---
    if any(np.isnan(x) for x in (kappa, theta, xi, rho, v0)):
        return {"status": "CALIBRATION FAILED", "reason": "one or more parameters could not be estimated (NaN)"}
    if not (0 < kappa <= 1.0):
        return {"status": "CALIBRATION FAILED", "reason": f"kappa (per day) out of bounds (0,1] (kappa={kappa:.4f})"}
    if not (theta > 0):
        return {"status": "CALIBRATION FAILED", "reason": f"theta constraint violated (theta={theta:.6f})"}
    if not (xi >= 0):
        return {"status": "CALIBRATION FAILED", "reason": f"xi constraint violated (xi={xi:.4f})"}
    if not (-1.0 <= rho <= 1.0):
        return {"status": "CALIBRATION FAILED", "reason": f"rho constraint violated (rho={rho:.4f})"}
    if not (v0 >= 0):
        return {"status": "CALIBRATION FAILED", "reason": f"v0 constraint violated (v0={v0:.6f})"}

    status = "OK"
    xi = max(xi, 1e-8)
    xi_max = float(np.sqrt(2.0 * kappa * theta)) * 0.99  # Feller condition
    if xi > xi_max:
        status = f"OK (xi capped {xi:.4g}->{xi_max:.4g} to satisfy Feller 2*kappa*theta>xi^2)"
        xi = xi_max
    return HestonParams(kappa=kappa, theta=theta, xi=xi, rho=rho, v0=max(v0, 1e-8),
                         dt=1.0, status=status)


# ─────────────────────────────────────────────
# 5b. HISTORICAL CALIBRATION — JUMP-DIFFUSION
# ─────────────────────────────────────────────
@dataclass
class JumpParams:
    lam: float          # jump intensity (jumps per trading day)
    mu_j: float         # mean jump size (log-return space)
    sigma_j: float       # jump size std dev
    z_threshold: float
    status: str = "OK"


def calibrate_jump_diffusion(prices: pd.Series,
                              z_threshold: float = DEFAULT_JUMP_Z_THRESHOLD) -> JumpParams:
    """Robust MAD-based separation of jump vs. diffusive returns (replaces
    the legacy fixed 2.5-sigma threshold used in common.run_jump_diffusion)."""
    lr = np.log(prices / prices.shift(1)).dropna()
    n = len(lr)
    if n < 30:
        return JumpParams(lam=0.02, mu_j=0.0, sigma_j=float(lr.std() * 0.8) if n > 1 else 0.01,
                           z_threshold=z_threshold, status="FALLBACK: insufficient history")

    jump_mask = _mad_jump_mask(lr, z_threshold)
    jr = lr[jump_mask]

    if len(jr) > 2:
        lam = len(jr) / n
        mu_j = float(jr.mean())
        sigma_j = float(jr.std()) if len(jr) > 1 else float(lr.std() * 0.8)
        status = "OK"
    else:
        diffusive_sigma = float(lr[~jump_mask].std()) if (~jump_mask).sum() > 5 else float(lr.std())
        lam, mu_j, sigma_j = 0.02, 0.0, diffusive_sigma * 0.8
        status = "FALLBACK: too few detected jumps for a stable estimate"

    return JumpParams(lam=lam, mu_j=mu_j, sigma_j=max(sigma_j, 1e-8),
                       z_threshold=z_threshold, status=status)
