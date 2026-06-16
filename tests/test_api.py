"""API smoke tests using FastAPI's TestClient (skips endpoints whose model artifact
is missing, so it is safe in a fresh checkout)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src import config
from src.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.skipif(not (config.MODELS_DIR / "satisfaction_model.joblib").exists(),
                    reason="satisfaction model not trained")
def test_predict_satisfaction(client):
    payload = {
        "product_value": 120.0, "freight_value": 18.0, "order_value": 138.0,
        "n_items": 1, "n_sellers": 1, "max_installments": 1,
        "delivery_days": 40.0, "estimated_days": 15.0, "delivery_delay_days": 25.0,
        "is_late": 1, "order_dow": 2, "order_hour": 14,
        "payment_type": "credit_card", "customer_state": "SP",
    }
    r = client.post("/predict/satisfaction", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["low_review_probability"] <= 1.0
    # A very-late delivery should carry meaningful low-review risk.
    assert body["low_review_probability"] > 0.2
