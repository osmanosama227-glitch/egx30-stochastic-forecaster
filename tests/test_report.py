"""
tests/test_report.py — PDF report generation tests.
"""

from datetime import datetime
import report as rp


def _sample_kwargs(**overrides):
    base = dict(
        ticker="COMI.CA", ticker_name="Commercial International Bank",
        regime="bull", weight_source="backtest",
        s0=68.4, last_price_date="01 Aug 2026", forecast_days=15,
        generated_at=datetime(2026, 8, 3, 10, 30),
        exp_price=71.2, exp_ret=4.1, real_ret=2.6, prob_gain=0.58, prob_loss=0.42,
        sharpe=0.85, vol_ann=27.3, signal="Model mean above last close",
        model_rows=[
            dict(model="GBM", target=71.0, ret_pct=3.8, p5=64.1, p95=78.9, loss_prob_pct=41, signal="Model mean above last close"),
            dict(model="Ensemble", target=71.2, ret_pct=4.1, p5=64.0, p95=79.0, loss_prob_pct=42, signal="Model mean above last close"),
        ],
        risk_rows=[
            ("Historical 1-day VaR 95% (5th percentile of daily log returns, 2020-01-01–2026-12-22)", "2.310% loss", "losses were worse than this on about 5% of days"),
            ("Max Drawdown", "-38.20%", "Worst peak-to-trough"),
        ],
    )
    base.update(overrides)
    return base


def test_pdf_is_valid_and_nonempty():
    pdf_bytes = rp.build_forecast_pdf(**_sample_kwargs())
    assert pdf_bytes[:4] == b"%PDF"
    assert len(pdf_bytes) > 500


def test_pdf_handles_all_six_models_and_full_risk_table():
    models = ["GBM", "GARCH", "Jump-Diffusion", "ARIMA", "Heston", "Ensemble"]
    kwargs = _sample_kwargs(
        model_rows=[
            dict(model=m, target=23 + i, ret_pct=-9.8 + i, p5=18 + i, p95=28 + i,
                 loss_prob_pct=69 - i, signal="Model mean below last close")
            for i, m in enumerate(models)
        ],
        risk_rows=[
            ("Historical 1-day VaR 95% (5th percentile of daily log returns, 2020-01-01–2026-12-22)", "3.100% loss", "losses were worse than this on about 5% of days"),
            ("Historical 1-day VaR 99% (1st percentile of daily log returns, 2020-01-01–2026-12-22)", "5.400% loss", "losses were worse than this on about 1% of days"),
            ("Historical 1-day CVaR 95% (daily)", "4.700% loss", "average loss on the worst ~5% of days"),
            ("Max Drawdown", "-52.30%", "Worst peak-to-trough"),
            ("Skewness", "-0.812", ">0 = right-skewed"),
            ("Excess Kurtosis", "4.220", ">0 = fat tails"),
            ("Trading Days", "900", "History used"),
        ],
    )
    pdf_bytes = rp.build_forecast_pdf(**kwargs)
    assert pdf_bytes[:4] == b"%PDF"


def test_pdf_handles_shock_scenario():
    pdf_bytes = rp.build_forecast_pdf(**_sample_kwargs(
        shock_desc="EGP Devaluation · Day 5 · -20% impact"
    ))
    assert pdf_bytes[:4] == b"%PDF"


def test_pdf_handles_no_shock():
    pdf_bytes = rp.build_forecast_pdf(**_sample_kwargs(shock_desc=None))
    assert pdf_bytes[:4] == b"%PDF"


def test_pdf_handles_equal_weight_source():
    pdf_bytes = rp.build_forecast_pdf(**_sample_kwargs(weight_source="equal"))
    assert pdf_bytes[:4] == b"%PDF"


def test_plain_strips_emoji_but_keeps_text():
    assert rp._plain("🟢 Model mean well above last close") == "Model mean well above last close"
    assert rp._plain("🔴 Simulated paths mostly end below last close") == "Simulated paths mostly end below last close"
    assert rp._plain("Model mean near/above last close") == "Model mean near/above last close"


def test_pdf_handles_negative_and_extreme_values():
    pdf_bytes = rp.build_forecast_pdf(**_sample_kwargs(
        exp_ret=-99.9, real_ret=-105.2, sharpe=-3.7, vol_ann=250.0,
        prob_gain=0.01, prob_loss=0.99, signal="Simulated paths mostly end below last close",
    ))
    assert pdf_bytes[:4] == b"%PDF"
