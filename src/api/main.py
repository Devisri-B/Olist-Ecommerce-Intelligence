"""FastAPI service exposing the trained models (ML-engineering / serving layer).

Endpoints
---------
GET  /health                    liveness + which artifacts are loaded
POST /predict/satisfaction      low-review risk score for an order
GET  /recommend/{product_id}    "frequently bought together" recommendations
GET  /search/reviews?q=...      semantic search over customer reviews (GenAI)
POST /sentiment                 sentiment of a free-text review

Run:
    uvicorn src.api.main:app --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src import config
from src.utils import get_logger

log = get_logger("api")
ARTIFACTS: dict = {}


def _try_load(name: str, path):
    try:
        ARTIFACTS[name] = joblib.load(path)
        log.info("loaded %s", name)
    except Exception as exc:
        log.warning("could not load %s (%s) — run the pipeline first", name, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _try_load("satisfaction", config.MODELS_DIR / "satisfaction_model.joblib")
    _try_load("recommender", config.MODELS_DIR / "recommender.joblib")
    _try_load("sentiment", config.MODELS_DIR / "sentiment_model.joblib")
    # RAG is lazy-loaded (heavy) on first search call.
    yield
    ARTIFACTS.clear()


app = FastAPI(title="Olist E-Commerce Intelligence API", version="0.1.0", lifespan=lifespan)


# --------------------------- schemas --------------------------------------- #
class OrderFeatures(BaseModel):
    product_value: float = Field(..., examples=[120.0])
    freight_value: float = Field(..., examples=[18.0])
    order_value: float = Field(..., examples=[138.0])
    n_items: int = 1
    n_sellers: int = 1
    max_installments: int = 1
    delivery_days: float = Field(..., examples=[12.0])
    estimated_days: float = Field(..., examples=[15.0])
    delivery_delay_days: float = Field(..., examples=[-3.0])
    is_late: int = 0
    order_dow: int = 2
    order_hour: int = 14
    payment_type: str = "credit_card"
    customer_state: str = "SP"


class ReviewText(BaseModel):
    text: str = Field(..., examples=["produto excelente chegou antes do prazo"])


# --------------------------- endpoints ------------------------------------- #
@app.get("/health")
def health():
    return {"status": "ok", "artifacts_loaded": sorted(ARTIFACTS.keys())}


@app.post("/predict/satisfaction")
def predict_satisfaction(order: OrderFeatures):
    art = ARTIFACTS.get("satisfaction")
    if art is None:
        raise HTTPException(503, "satisfaction model not loaded")
    X = pd.DataFrame([order.model_dump()])
    proba = float(art["pipeline"].predict_proba(X)[:, 1][0])
    return {
        "low_review_probability": round(proba, 4),
        "risk_flag": bool(proba >= art["threshold"]),
        "threshold": round(art["threshold"], 4),
    }


@app.get("/recommend/{product_id}")
def recommend(product_id: str, k: int = Query(5, ge=1, le=20)):
    art = ARTIFACTS.get("recommender")
    if art is None:
        raise HTTPException(503, "recommender not loaded")
    cooc = art["cooccurrence"]
    recs = [pid for pid, _ in cooc.get(product_id, [])][:k]
    fallback = False
    if not recs:  # cold-start -> popular items
        recs = art["popularity"]["product_id"].head(k).tolist()
        fallback = True
    return {"product_id": product_id, "recommendations": recs, "cold_start_fallback": fallback}


@app.post("/sentiment")
def sentiment(review: ReviewText):
    art = ARTIFACTS.get("sentiment")
    if art is None:
        raise HTTPException(503, "sentiment model not loaded")
    from src.nlp.sentiment import clean
    X = art["vectorizer"].transform([clean(review.text)])
    proba = float(art["classifier"].predict_proba(X)[:, 1][0])
    return {"sentiment": "positive" if proba >= 0.5 else "negative",
            "positive_probability": round(proba, 4)}


@app.get("/search/reviews")
def search_reviews(q: str = Query(..., min_length=2), k: int = Query(5, ge=1, le=20)):
    if "rag" not in ARTIFACTS:
        try:
            from src.genai.rag import ReviewRAG
            ARTIFACTS["rag"] = ReviewRAG()
        except Exception as exc:
            raise HTTPException(503, f"review index unavailable ({exc}); run "
                                     "`python -m src.genai.rag --build`") from exc
    return {"query": q, "results": ARTIFACTS["rag"].search(q, k=k)}


# --------------------- Causal Decision Engine Endpoints -------------------- #
class CUPEDSimRequest(BaseModel):
    baseline_mean: float = Field(100.0, description="Baseline metric mean")
    baseline_std: float = Field(40.0, description="Baseline metric standard deviation")
    correlation: float = Field(0.65, ge=0.0, le=0.99, description="Correlation with pre-experiment covariate")
    mde_rel: float = Field(0.05, gt=0.0, description="Relative minimum detectable effect")
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    power: float = Field(0.80, gt=0.0, lt=1.0)


class CustomerUpliftFeatures(BaseModel):
    recency_days: float = Field(..., examples=[120.0])
    frequency: int = Field(..., examples=[2])
    monetary: float = Field(..., examples=[180.0])
    avg_order_value: float = Field(..., examples=[90.0])
    avg_delivery_days: float = Field(..., examples=[11.0])
    late_rate: float = Field(..., examples=[0.05])
    avg_installments: float = Field(..., examples=[2.0])
    tenure_days: int = Field(..., examples=[240])
    is_repeat_buyer: int = Field(..., examples=[1])


class DriftCheckRequest(BaseModel):
    reference_sample: list[float]
    target_sample: list[float]


@app.post("/causal/cuped/simulate")
def simulate_cuped(req: CUPEDSimRequest):
    from src.causal.cuped import CUPEDEngine
    return CUPEDEngine.simulate_cuped_power_curve(
        baseline_mean=req.baseline_mean,
        baseline_std=req.baseline_std,
        correlation=req.correlation,
        mde_rel=req.mde_rel,
        alpha=req.alpha,
        power=req.power,
    )


@app.post("/causal/uplift/score")
def score_uplift(customer: CustomerUpliftFeatures):
    from scipy.special import expit

    from src.causal.uplift import UpliftSegmenter

    # Fast calibrated proxy inference based on Olist CATE drivers
    rec = customer.recency_days
    rec_sweet_spot = float(np.exp(-((rec - 120) ** 2) / (2 * (80 ** 2))))
    persuadable = 0.16 * rec_sweet_spot * (1.0 + 0.3 * customer.is_repeat_buyer)
    sure_thing = -0.08 if customer.frequency >= 3 and rec < 60 else 0.0
    lost_cause = -0.10 * max(0.0, (rec - 400) / 300)
    sleeping_dog = -0.06 * (customer.late_rate / 0.5) if customer.late_rate > 0.20 else 0.0

    cate = float(persuadable + sure_thing + lost_cause + sleeping_dog)
    baseline_intent = float(expit(-2.4 - 0.0035 * (rec - 200) + 0.55 * np.log1p(customer.frequency)))

    quadrant = UpliftSegmenter.segment(np.array([cate]), np.array([baseline_intent]))[0]

    action_map = {
        "Persuadables": "TARGET: High incremental return. Send promotional discount.",
        "Sure Things": "DO NOT DISCOUNT: Organic buyer. Maintain engagement without margin giveaway.",
        "Lost Causes": "DO NOT SPEND: Inactive dormant user. Suppress from paid campaigns.",
        "Sleeping Dogs": "DO NOT TOUCH: Negative uplift / delivery fatigue. Outreach increases churn risk.",
    }

    return {
        "predicted_cate": round(cate, 4),
        "baseline_conversion_probability": round(baseline_intent, 4),
        "uplift_quadrant": quadrant,
        "recommended_action": action_map.get(quadrant, "Evaluate"),
    }


@app.get("/causal/observational/report")
def observational_report():
    import json
    p = config.REPORTS_DIR / "causal_engine.json"
    if not p.exists():
        raise HTTPException(503, "Causal engine report not generated yet. Run scripts/run_causal_engine.py")
    data = json.loads(p.read_text())
    return data.get("observational", {})


@app.post("/causal/drift/check")
def check_drift(req: DriftCheckRequest):
    from src.causal.monitoring import compute_psi, compute_wasserstein
    psi_val = compute_psi(np.array(req.reference_sample), np.array(req.target_sample))
    w_dist = compute_wasserstein(np.array(req.reference_sample), np.array(req.target_sample))
    status = "RED" if psi_val > 0.25 else ("AMBER" if psi_val >= 0.10 else "GREEN")
    return {
        "psi": round(psi_val, 4),
        "wasserstein_distance": round(w_dist, 4),
        "status": status,
        "action_required": bool(psi_val >= 0.10),
    }

