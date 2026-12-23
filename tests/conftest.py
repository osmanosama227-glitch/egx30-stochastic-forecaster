"""
tests/conftest.py — shared fixtures for the EGX30 Stochastic Forecaster test suite.

Deliberately does NOT hit yfinance / the network: tests must be
deterministic and runnable in CI/offline. All price series here are
synthetic but shaped like real EGX daily closes (log-normal-ish, positive,
business-day indexed).
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_prices(n, mu=0.0003, sigma=0.018, seed=0, start="2022-01-01"):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(start, periods=n)
    rets = rng.normal(mu, sigma, n)
    return pd.Series(100.0 * np.exp(np.cumsum(rets)), index=dates)


@pytest.fixture
def bull_prices():
    return make_prices(400, mu=0.0015, sigma=0.015, seed=1)


@pytest.fixture
def bear_prices():
    return make_prices(400, mu=-0.0015, sigma=0.02, seed=2)


@pytest.fixture
def flat_prices():
    return make_prices(400, mu=0.0, sigma=0.003, seed=3)


@pytest.fixture
def min_length_prices():
    return make_prices(60, mu=0.0005, sigma=0.02, seed=4)


@pytest.fixture
def crisis_prices():
    return make_prices(300, mu=-0.001, sigma=0.05, seed=5)


@pytest.fixture
def long_prices():
    """700 trading days — enough history for a real multi-fold backtest."""
    return make_prices(700, mu=0.0004, sigma=0.017, seed=11)


ALL_MODEL_NAMES = ["GBM", "GARCH", "Jump-Diffusion", "ARIMA", "Heston"]
