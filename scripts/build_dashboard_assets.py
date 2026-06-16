"""Generate the small, committed assets that make the Streamlit dashboard fully
self-contained on a hosted deployment (e.g. Streamlit Community Cloud) where the
gitignored raw data / model artifacts are absent.

Writes to dashboard/assets/ (all tiny, all derived aggregates — no raw dataset):
    monthly_gmv.csv          month, gmv
    top_categories.csv       category, revenue
    gmv_by_state.csv         state, gmv
    segment_summary.csv      segment, customers, revenue
    review_index_demo.pkl    compact semantic-search index (sample of reviews)

Run locally AFTER `python scripts/run_pipeline.py`:
    python scripts/build_dashboard_assets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/x.py`

import pandas as pd

from src import config
from src.genai.rag import build_index
from src.utils import get_logger

log = get_logger("build_assets")

ASSETS = config.ROOT / "dashboard" / "assets"
DEMO_INDEX = ASSETS / "review_index_demo.pkl"
DEMO_DOCS = 2500  # keeps the committed index a few MB


def build_summaries() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    om = pd.read_parquet(config.PROCESSED_DIR / "order_master.parquet")
    om = om[om["order_status"] == "delivered"]

    monthly = (om.groupby("order_month")["order_value"].sum()
               .reset_index().rename(columns={"order_value": "gmv"}).iloc[1:-1])
    monthly.to_csv(ASSETS / "monthly_gmv.csv", index=False)

    state = (om.groupby("customer_state")["order_value"].sum().nlargest(15)
             .reset_index().rename(columns={"order_value": "gmv", "customer_state": "state"}))
    state.to_csv(ASSETS / "gmv_by_state.csv", index=False)

    cat = pd.read_parquet(config.PROCESSED_DIR / "product_catalog.parquet")
    top = (cat.groupby("category")["revenue"].sum().nlargest(15)
           .reset_index())
    top.to_csv(ASSETS / "top_categories.csv", index=False)

    seg = pd.read_parquet(config.PROCESSED_DIR / "customer_segments.parquet")
    seg_summary = (seg.groupby("segment")
                   .agg(customers=("customer_unique_id", "count"),
                        revenue=("monetary", "sum")).reset_index())
    seg_summary.to_csv(ASSETS / "segment_summary.csv", index=False)

    log.info("wrote summary CSVs to %s", ASSETS)


def build_demo_index() -> None:
    build_index(max_docs=DEMO_DOCS, out_path=DEMO_INDEX)


if __name__ == "__main__":
    build_summaries()
    build_demo_index()
    log.info("Dashboard assets ready in %s", ASSETS)
