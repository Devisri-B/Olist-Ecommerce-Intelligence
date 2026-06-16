"""Data-contract tests: guard the schema/quality assumptions the models rely on.

These run against the processed parquet files if present; otherwise they skip so
the suite stays green in a fresh checkout / CI without the (gitignored) data.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src import config

pytestmark = pytest.mark.skipif(
    not (config.PROCESSED_DIR / "order_model.parquet").exists(),
    reason="processed data not built (run scripts/run_pipeline.py)")


def _load(name):
    return pd.read_parquet(config.PROCESSED_DIR / name)


def test_order_model_has_target_and_no_leakage():
    df = _load("order_model.parquet")
    assert "low_review" in df.columns
    assert set(df["low_review"].unique()) <= {0, 1}
    # review_score is the label source and must NOT be a feature.
    from src.models.satisfaction import CATEGORICAL, NUMERIC
    assert "review_score" not in NUMERIC + CATEGORICAL


def test_low_review_rate_is_reasonable():
    df = _load("order_model.parquet")
    rate = df["low_review"].mean()
    assert 0.05 < rate < 0.30, f"unexpected positive rate {rate:.3f}"


def test_customer_features_unique_customers():
    df = _load("customer_features.parquet")
    assert df["customer_unique_id"].is_unique
    assert (df["monetary"] >= 0).all()
    assert (df["recency_days"] >= 0).all()


def test_daily_sales_positive_and_sorted():
    df = _load("daily_sales.parquet")
    assert (df["revenue"] > 0).all()
    assert df["date"].is_monotonic_increasing
