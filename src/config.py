"""Central configuration for the Olist E-Commerce Intelligence project.

All paths are resolved relative to the repository root so the code runs the
same way from a notebook, a script, the API, or CI.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _d in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Data source -----------------------------------------------------------
KAGGLE_DATASET = "olistbr/brazilian-ecommerce"

RAW_FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# --- Modeling defaults -----------------------------------------------------
RANDOM_STATE = 42

# Reference "today" for recency features. Olist data runs 2016-09 .. 2018-10,
# so we anchor to the day after the last observed order rather than wall-clock.
SNAPSHOT_OFFSET_DAYS = 1

# Flagship supervised target: an order is "unsatisfied" if its review score is
# <= this threshold. On Olist ~15% of orders fall here — a realistic, business-
# relevant, imbalanced classification problem (proactive customer-service).
LOW_REVIEW_THRESHOLD = 2

# Review scores 1-2 => negative, 3 => neutral, 4-5 => positive.
SENTIMENT_BINS = {"negative": (1, 2), "neutral": (3, 3), "positive": (4, 5)}

# Sentence-transformers model for semantic search / RAG (runs locally, no key).
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

__all__ = [name for name in dir() if name.isupper()]
