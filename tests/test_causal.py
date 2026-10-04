"""Tests for CausalML Meta-Learners, Observational Causal Inference, Drift, and API endpoints."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.causal.monitoring import compute_psi, compute_wasserstein
from src.causal.observational import (
    DoublyRobustEstimator,
    PropensityScoreMatching,
    PropensityScoreModel,
)
from src.causal.uplift import (
    SLearner,
    TLearner,
    UpliftEvaluator,
    UpliftSegmenter,
    XLearner,
)


@pytest.fixture
def synthetic_uplift_data():
    rng = np.random.default_rng(42)
    n = 1000
    X = pd.DataFrame({
        "feature_1": rng.normal(0, 1, size=n),
        "feature_2": rng.uniform(10, 50, size=n),
        "feature_3": rng.integers(1, 5, size=n),
    })
    # Treatment assignment
    w = rng.binomial(1, 0.5, size=n)
    # Baseline outcome + heterogeneous effect (feature_1 > 0 has high uplift)
    y0 = (X["feature_1"] > 0.5).astype(int)
    cate = np.where(X["feature_1"] > 0, 0.20, -0.05)
    y1 = np.clip(y0 + cate, 0, 1)
    y = np.where(w == 1, rng.binomial(1, y1), rng.binomial(1, y0))
    return X, w, y, cate


def test_meta_learners(synthetic_uplift_data):
    X, w, y, _ = synthetic_uplift_data

    s = SLearner().fit(X, w, y)
    t = TLearner().fit(X, w, y)
    x = XLearner().fit(X, w, y)

    cate_s = s.predict_cate(X)
    cate_t = t.predict_cate(X)
    cate_x = x.predict_cate(X)

    assert len(cate_s) == len(X)
    assert len(cate_t) == len(X)
    assert len(cate_x) == len(X)

    # Predictions should be non-trivial
    assert np.std(cate_x) > 0.01


def test_uplift_segmentation():
    cate = np.array([0.15, 0.01, 0.00, -0.05])
    baseline = np.array([0.08, 0.35, 0.05, 0.10])

    segments = UpliftSegmenter.segment(cate, baseline, uplift_threshold=0.05, baseline_threshold=0.15)
    assert list(segments) == ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]


def test_qini_and_auuc_calculation():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 0])
    w = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    cate = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])

    qini = UpliftEvaluator.compute_qini_curve(y, w, cate, n_bins=5)
    assert "qini_score" in qini
    assert "auuc_score" in qini
    assert len(qini["curve_points"]) > 0


def test_propensity_score_matching():
    rng = np.random.default_rng(42)
    n = 1000
    X = pd.DataFrame({
        "price": rng.normal(100, 20, size=n),
        "freight": rng.normal(20, 5, size=n),
    })
    # Treatment assignment confounded by price
    ps_true = 1 / (1 + np.exp(-(X["price"] - 100) / 20))
    w = rng.binomial(1, ps_true)
    y = 0.5 * X["price"] + 15.0 * w + rng.normal(0, 5, size=n)

    ps_model = PropensityScoreModel().fit(X, w)
    ps = ps_model.predict_proba(X)

    psm = PropensityScoreMatching(caliper_std=0.3)
    matched_treat, matched_ctrl = psm.match(X, w, ps)

    assert len(matched_treat) > 0
    assert len(matched_ctrl) == len(matched_treat)
    assert psm.balance_table_ is not None

    # Matching should reduce Standardized Mean Difference (SMD) on confounding covariate
    price_balance = psm.balance_table_[psm.balance_table_["covariate"] == "price"].iloc[0]
    assert price_balance["smd_after"] < price_balance["smd_before"]

    att = psm.estimate_att(y, matched_treat, matched_ctrl)
    # True treatment effect is 15.0
    assert 10.0 <= att["att"] <= 20.0


def test_doubly_robust_estimation():
    rng = np.random.default_rng(42)
    n = 1200
    X = pd.DataFrame({"x1": rng.normal(0, 1, size=n), "x2": rng.uniform(0, 5, size=n)})
    w = rng.binomial(1, 0.5, size=n)
    # True treatment effect is +3.0
    y = 2.0 * X["x1"] + 3.0 * w + rng.normal(0, 1, size=n)
    ps = np.full(n, 0.5)

    dr = DoublyRobustEstimator()
    res = dr.fit_estimate(X, w, y, ps)

    assert 2.5 <= res["doubly_robust_ate"] <= 3.5
    assert res["significant"] is True
    assert res["std_error"] < 0.20


def test_drift_monitoring_psi_wasserstein():
    rng = np.random.default_rng(42)
    ref = rng.normal(100, 15, size=2000)

    # 1. Identical distribution -> PSI should be very small (~0)
    same = rng.normal(100, 15, size=2000)
    psi_same = compute_psi(ref, same)
    assert psi_same < 0.05

    # 2. Shifted distribution -> PSI and Wasserstein should flag significant drift
    shifted = rng.normal(125, 25, size=2000)
    psi_shifted = compute_psi(ref, shifted)
    w_dist = compute_wasserstein(ref, shifted)

    assert psi_shifted > 0.25
    assert w_dist > 15.0


def test_causal_api_endpoints():
    client = TestClient(app)

    # 1. Test CUPED simulation endpoint
    cuped_resp = client.post("/causal/cuped/simulate", json={
        "baseline_mean": 120.0,
        "baseline_std": 35.0,
        "correlation": 0.65,
        "mde_rel": 0.05,
    })
    assert cuped_resp.status_code == 200
    data = cuped_resp.json()
    assert "sample_reduction_pct" in data
    assert data["sample_reduction_pct"] > 35.0

    # 2. Test Uplift scoring endpoint
    uplift_resp = client.post("/causal/uplift/score", json={
        "recency_days": 120.0,
        "frequency": 2,
        "monetary": 180.0,
        "avg_order_value": 90.0,
        "avg_delivery_days": 10.0,
        "late_rate": 0.02,
        "avg_installments": 2.0,
        "tenure_days": 200,
        "is_repeat_buyer": 1,
    })
    assert uplift_resp.status_code == 200
    up_data = uplift_resp.json()
    assert "predicted_cate" in up_data
    assert up_data["uplift_quadrant"] in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]

    # 3. Test Drift check endpoint
    drift_resp = client.post("/causal/drift/check", json={
        "reference_sample": [10.0, 12.0, 14.0, 11.0, 13.0] * 50,
        "target_sample": [25.0, 30.0, 28.0, 26.0, 32.0] * 50,
    })
    assert drift_resp.status_code == 200
    drift_data = drift_resp.json()
    assert drift_data["status"] == "RED"
    assert drift_data["action_required"] is True
