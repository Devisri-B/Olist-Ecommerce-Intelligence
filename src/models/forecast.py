"""Weekly revenue forecasting with a seasonal statistical model.

Olist's daily series is noisy and its final ~2 weeks are truncated (the dataset
was cut mid-stream), so we forecast **weekly GMV** and trim the incomplete tail
before evaluating on a time-ordered hold-out (no shuffling). We report MAPE / RMSE
and compare Holt-Winters (ETS) against a seasonal-naive baseline.

Usage:
    python -m src.models.forecast
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src import config
from src.utils import get_logger
from src.utils.viz import PALETTE, save, set_style

warnings.filterwarnings("ignore")
log = get_logger("models.forecast")

TRIM_WEEKS = 2  # drop the final (incomplete) weeks at the data boundary


def load_weekly() -> pd.Series:
    daily = pd.read_parquet(config.PROCESSED_DIR / "daily_sales.parquet")
    s = daily.set_index("date")["revenue"].asfreq("D").fillna(0.0)
    s = s[s.index >= "2017-01-01"]
    weekly = s.resample("W-SUN").sum()
    weekly = weekly.iloc[:-TRIM_WEEKS]          # drop truncated tail
    weekly = weekly[weekly > 0]
    return weekly


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def run(horizon: int = 8) -> dict:
    set_style()
    s = load_weekly()
    train, test = s.iloc[:-horizon], s.iloc[-horizon:]

    model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=52
        if len(train) > 104 else 13, initialization_method="estimated",
    ).fit()
    fc = model.forecast(horizon)

    # Seasonal-naive baseline: repeat the value from `horizon` weeks earlier.
    naive = train.iloc[-horizon:].values

    metrics = {
        "granularity": "weekly",
        "horizon_weeks": horizon,
        "train_weeks": int(len(train)),
        "ets_mape_pct": round(mape(test.values, fc.values), 2),
        "ets_rmse_brl": round(float(np.sqrt(np.mean((test.values - fc.values) ** 2))), 2),
        "naive_mape_pct": round(mape(test.values, naive), 2),
        "test_mean_weekly_revenue_brl": round(float(test.mean()), 2),
    }

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train.index[-40:], train.values[-40:] / 1000, color=PALETTE[0], label="train")
    ax.plot(test.index, test.values / 1000, color=PALETTE[1], marker="o", label="actual")
    ax.plot(fc.index, fc.values / 1000, color=PALETTE[3], ls="--", marker="x", label="ETS forecast")
    ax.set_title(f"Weekly GMV forecast — Holt-Winters (MAPE {metrics['ets_mape_pct']}%, "
                 f"naive {metrics['naive_mape_pct']}%)")
    ax.set_ylabel("Revenue (R$k)")
    ax.legend()
    save(fig, "08_forecast.png", config.FIGURES_DIR)

    (config.REPORTS_DIR / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Weekly forecast: ETS MAPE=%.1f%% vs seasonal-naive %.1f%% (%d-week hold-out)",
             metrics["ets_mape_pct"], metrics["naive_mape_pct"], horizon)
    return metrics


if __name__ == "__main__":
    run()
