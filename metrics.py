"""
metrics.py — descriptive risk metrics and forecast labels, Phase E.

Pure module: no Streamlit, no network, no I/O.

Two honesty fixes live here:

1. historical_var_cvar() reports BOTH sign conventions under unambiguous
   names. The old UI showed the raw (negative) return percentile labelled
   "VaR", which reads as a negative loss. Here ``p5_return`` keeps that
   signed percentile, while ``var95_loss`` / ``cvar95_loss`` are the same
   quantities as positive loss fractions, so a label can say "loss worse
   than X on about 5% of days" without a stray minus sign.

2. signal_label() is DESCRIPTIVE only. It states where the model's mean
   sits relative to the last close and how often simulated paths end
   below it. It contains no trading instruction of any kind, and its
   thresholds scale with sqrt(horizon / 10) so a 30-day mean return is
   not judged by 10-day cut-offs. The css classes returned ("pos",
   "neu", "neg") are the ones already defined in common.py.
"""

from __future__ import annotations

import math
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

__all__ = [
    "MIN_VAR_OBS",
    "historical_var_cvar",
    "signal_label",
    "signal_thresholds_text",
    "cairo_now",
]

# Below this many daily returns a 5% tail is <1 observation; report NaN
# rather than a percentile of almost nothing.
MIN_VAR_OBS = 20

_CAIRO = ZoneInfo("Africa/Cairo")


def historical_var_cvar(log_returns, levels=(0.95, 0.99)) -> dict:
    """Historical (empirical) VaR / CVaR of daily log returns.

    Parameters
    ----------
    log_returns : pd.Series or array-like of float
        Daily log returns as FRACTIONS (0.01 = +1%), not percent.
        NaN / infinite values are dropped before computing; ``n`` in the
        result is the count actually used.
    levels : tuple of float
        Confidence levels in (0, 1), e.g. (0.95, 0.99).

    Returns
    -------
    dict
        For each level L (with tail percentage t = round((1 - L) * 100)):

        * ``p{t}_return``   — the t-th percentile return, signed (usually
          negative). This is the number the old UI displayed as "VaR".
        * ``var{100-t}_loss``  — ``-p{t}_return``: the loss fraction that
          was exceeded on about t% of days. Positive when the tail
          percentile is a loss; it is NOT clipped at zero, so a negative
          value honestly means even that tail percentile was a gain.
        * ``cvar{100-t}_loss`` — minus the mean of all returns at or below
          ``p{t}_return``: the average loss on the worst ~t% of days.
          Always >= the corresponding var loss when both are losses.

        Plus ``n`` (observations used) and ``window_start`` /
        ``window_end`` ('YYYY-MM-DD' strings from the Series index, or
        None when there is no usable datetime index / no data).

        With the default levels the keys are p5_return, var95_loss,
        cvar95_loss, p1_return, var99_loss, cvar99_loss, n,
        window_start, window_end. All values are fractions; multiply by
        100 for percent display.

        Semantics, in plain words for the UI: "On about 5% of past days
        the loss was worse than var95_loss; on those days it averaged
        cvar95_loss." It is a description of the historical window, not
        a bound on future losses.

        Empty input, or fewer than MIN_VAR_OBS (20) usable returns,
        returns NaN for every percentile/VaR/CVaR value with ``n`` set to
        the usable count, so the UI can show "not enough history"
        instead of a fabricated number.
    """
    levels = tuple(levels)
    for level in levels:
        if not 0.0 < float(level) < 1.0:
            raise ValueError(f"VaR level must be in (0, 1), got {level!r}")

    if isinstance(log_returns, pd.Series):
        clean = log_returns.replace([np.inf, -np.inf], np.nan).dropna()
        values = clean.to_numpy(dtype=float)
        if len(clean) and isinstance(clean.index, pd.DatetimeIndex):
            window_start = clean.index.min().strftime("%Y-%m-%d")
            window_end = clean.index.max().strftime("%Y-%m-%d")
        else:
            window_start = window_end = None
    else:
        values = np.asarray(log_returns, dtype=float).ravel()
        values = values[np.isfinite(values)]
        window_start = window_end = None

    n = int(len(values))
    result: dict = {"n": n, "window_start": window_start, "window_end": window_end}

    for level in levels:
        tail_pct = int(round((1.0 - float(level)) * 100))
        conf_pct = int(round(float(level) * 100))
        if n < MIN_VAR_OBS:
            p_return = var_loss = cvar_loss = float("nan")
        else:
            # Linear-interpolation percentile, same definition the old UI
            # used via np.percentile(lr, 5) / np.percentile(lr, 1).
            p_return = float(np.percentile(values, (1.0 - float(level)) * 100.0))
            var_loss = -p_return
            tail = values[values <= p_return]
            cvar_loss = float(-tail.mean()) if len(tail) else float("nan")
        result[f"p{tail_pct}_return"] = p_return
        result[f"var{conf_pct}_loss"] = var_loss
        result[f"cvar{conf_pct}_loss"] = cvar_loss
    return result


def _horizon_scale(horizon_days) -> float:
    horizon_days = float(horizon_days)
    if not math.isfinite(horizon_days) or horizon_days <= 0:
        raise ValueError(f"horizon_days must be positive, got {horizon_days!r}")
    return math.sqrt(horizon_days / 10.0)


def signal_label(ret_pct, prob_loss, horizon_days=10) -> tuple[str, str]:
    """Descriptive label for a forecast, as (label, css_class).

    Parameters
    ----------
    ret_pct : float
        Model mean return over the horizon, in PERCENT (12.5 = +12.5%
        versus the last close).
    prob_loss : float
        Fraction of simulated paths ending below the last close, in
        [0, 1] (0.35 = 35% of paths). Passing a percent here raises
        ValueError rather than silently mislabelling.
    horizon_days : float
        Forecast horizon in trading days. The return thresholds below
        are stated for 10 days and scale by sqrt(horizon_days / 10).

    Rules, in order (first match wins):
      1. prob_loss > 0.60
             -> "Simulated paths mostly end below last close", "neg"
      2. ret_pct > 20*scale and prob_loss < 0.30
             -> "Model mean well above last close", "pos"
      3. ret_pct > 8*scale and prob_loss < 0.40
             -> "Model mean above last close", "pos"
      4. ret_pct > 0
             -> "Model mean near/above last close", "neu"
      5. otherwise
             -> "Model mean below last close", "neg"

    Rule 1 is checked first on purpose: a skewed simulation can have a
    positive mean while most paths still lose, and the label must say so.

    NaN inputs return ("Insufficient data for a descriptive label",
    "neu"). The label describes the simulation output only; it is not a
    recommendation (see signal_thresholds_text for the UI wording).
    """
    scale = _horizon_scale(horizon_days)
    ret_pct = float(ret_pct)
    prob_loss = float(prob_loss)
    if math.isnan(ret_pct) or math.isnan(prob_loss):
        return "Insufficient data for a descriptive label", "neu"
    if not 0.0 <= prob_loss <= 1.0:
        raise ValueError(
            f"prob_loss must be a fraction in [0, 1], got {prob_loss!r}"
        )
    if prob_loss > 0.60:
        return "Simulated paths mostly end below last close", "neg"
    if ret_pct > 20.0 * scale and prob_loss < 0.30:
        return "Model mean well above last close", "pos"
    if ret_pct > 8.0 * scale and prob_loss < 0.40:
        return "Model mean above last close", "pos"
    if ret_pct > 0:
        return "Model mean near/above last close", "neu"
    return "Model mean below last close", "neg"


def signal_thresholds_text(horizon_days=10) -> str:
    """Plain-words explanation of signal_label() for display under it.

    States the actual (horizon-scaled) thresholds so the label is
    auditable, and that it is descriptive, not a recommendation.
    """
    scale = _horizon_scale(horizon_days)
    horizon = float(horizon_days)
    horizon_txt = f"{horizon:g}"
    return (
        f"How this label is chosen ({horizon_txt}-trading-day horizon): "
        f"if more than 60% of simulated paths end below the last close, "
        f"the label says so. Otherwise it compares the model mean return "
        f"with the last close: more than {20.0 * scale:.1f}% above (with "
        f"under 30% of paths below) is 'well above', more than "
        f"{8.0 * scale:.1f}% above (under 40% of paths below) is 'above', "
        f"any smaller positive mean is 'near/above', and a mean at or "
        f"below the last close is 'below'. The percentage cut-offs grow "
        f"with the square root of the horizon. This label only describes "
        f"the simulation output; it is descriptive, not a recommendation, "
        f"and the model mean is not a prediction of where the price will be."
    )


def cairo_now() -> datetime:
    """Current time in Egypt as a timezone-aware datetime (Africa/Cairo).

    Use for "as of" timestamps so they do not silently depend on the
    timezone of whatever machine happens to run the app.
    """
    return datetime.now(_CAIRO)
