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
