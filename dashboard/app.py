"""Interactive Streamlit dashboard for the Olist E-Commerce Intelligence project.

Run:
    streamlit run dashboard/app.py

Tabs: Executive KPIs · Customer Segments · Satisfaction Risk · Reviews (GenAI).
Reads the artifacts produced by the pipeline (see `scripts/run_pipeline.py`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# Streamlit puts the script's folder (dashboard/) on sys.path, NOT the repo root,
# so `import src...` fails without this. Must run before any `from src ...`.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Olist E-Commerce Intelligence", layout="wide", page_icon="🛒")


@st.cache_data
def load_json(name):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else {}


ASSETS = ROOT / "dashboard" / "assets"
DEMO_INDEX = ASSETS / "review_index_demo.pkl"


@st.cache_data
def load_parquet(name):
    p = PROC / name
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data
def load_asset(name):
    """Committed fallback summaries so the hosted app renders without raw data."""
    p = ASSETS / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


st.title("🛒 Olist E-Commerce Intelligence")
st.caption("Real Brazilian e-commerce data (Kaggle: olistbr/brazilian-ecommerce) — "
           "analytics, ML, forecasting, and GenAI in one project.")

kpis = load_json("kpis.json")
if not kpis:
    st.warning("No artifacts found. Run `python scripts/run_pipeline.py` first.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Executive KPIs", "👥 Segments", "⚠️ Satisfaction Risk", "💬 Reviews (GenAI)"])

# ------------------------------------------------------------------ KPIs
with tab1:
    c = st.columns(4)
    c[0].metric("GMV", f"R${kpis['gross_merchandise_value_brl']/1e6:.1f}M")
    c[1].metric("Orders", f"{kpis['orders']:,}")
    c[2].metric("Avg Order Value", f"R${kpis['avg_order_value_brl']:.0f}")
    c[3].metric("Late Delivery Rate", f"{kpis['late_delivery_rate_pct']:.1f}%")

    # Prefer live parquet; fall back to the committed monthly summary on cloud.
    om = load_parquet("order_master.parquet")
    if not om.empty:
        om = om[om["order_status"] == "delivered"]
        monthly = (om.groupby("order_month")["order_value"].sum().reset_index()
                   .rename(columns={"order_value": "gmv", "order_month": "month"}).iloc[1:-1])
    else:
        monthly = load_asset("monthly_gmv.csv").rename(columns={"order_month": "month"})

    if not monthly.empty:
        st.plotly_chart(px.line(monthly, x="month", y="gmv",
                                title="Monthly GMV (R$)", markers=True),
                        width="stretch")

    sv = kpis.get("satisfaction_vs_delivery", {})
    if sv:
        st.info(f"**Ops insight:** late deliveries have a "
                f"**{sv['late_delivery_lift_x']}× higher** bad-review rate "
                f"({sv['low_review_rate_late_pct']}% vs {sv['low_review_rate_on_time_pct']}%).")

    top = load_asset("top_categories.csv")
    if not top.empty:
        st.plotly_chart(px.bar(top.sort_values("revenue"), x="revenue", y="category",
                               orientation="h", title="Top categories by revenue (R$)"),
                        width="stretch")

# ------------------------------------------------------------------ Segments
with tab2:
    seg = load_parquet("customer_segments.parquet")
    if not seg.empty:
        summary = (seg.groupby("segment")
                   .agg(customers=("customer_unique_id", "count"),
                        revenue=("monetary", "sum")).reset_index())
    else:
        summary = load_asset("segment_summary.csv")  # committed fallback

    if summary.empty:
        st.info("Run the segmentation step to populate this tab.")
    else:
        col = st.columns(2)
        col[0].plotly_chart(px.bar(summary.sort_values("revenue"), x="revenue", y="segment",
                                   orientation="h", title="Revenue by RFM segment"),
                            width="stretch")
        col[1].plotly_chart(px.pie(summary, names="segment", values="customers",
                                   title="Customers by segment"), width="stretch")
        st.dataframe(summary.sort_values("revenue", ascending=False), width="stretch")

# ------------------------------------------------------------------ Satisfaction
with tab3:
    m = load_json("satisfaction_metrics.json")
    if m:
        c = st.columns(4)
        c[0].metric("ROC-AUC", m["roc_auc"])
        c[1].metric("PR-AUC", m["pr_auc"])
        c[2].metric("F1 @ threshold", m["f1_at_threshold"])
        c[3].metric("Base rate", f"{m['positive_rate']*100:.1f}%")
        shap_png = ROOT / "reports" / "figures" / "06_shap_importance.png"
        if shap_png.exists():
            st.image(str(shap_png), caption="SHAP — drivers of low-review risk")
    ab = load_json("ab_test.json")
    if ab:
        t = ab["hypothesis_test"]
        st.info(f"**Causal read:** late deliveries lift the bad-review rate from "
                f"{t['control_on_time']['bad_review_rate']*100:.1f}% to "
                f"{t['treatment_late']['bad_review_rate']*100:.1f}% "
                f"(adjusted OR {ab['adjusted_model']['adjusted_odds_ratio_is_late']}).")

# ------------------------------------------------------------------ GenAI
def _index_path():
    """Prefer the full local index; fall back to the committed compact demo index."""
    from src.genai.rag import INDEX_PATH
    if Path(INDEX_PATH).exists():
        return INDEX_PATH
    if DEMO_INDEX.exists():
        return DEMO_INDEX
    return None


@st.cache_resource
def get_rag(index_path: str):
    """Load the RAG index once per session (embedding model is heavy)."""
    from src.genai.rag import ReviewRAG
    return ReviewRAG(index_path=index_path)


with tab4:
    st.write("Semantic search over real customer reviews (multilingual embeddings).")
    idx = _index_path()
    if idx is None:
        st.info(
            "🔍 No review vector index found. Build one with "
            "`python scripts/build_dashboard_assets.py` (compact demo index) or "
            "`python -m src.genai.rag --build` (full index)."
        )
    else:
        if Path(idx) == DEMO_INDEX:
            st.caption("Using the committed compact demo index (2.5k reviews). "
                       "The full pipeline builds a 20k-review index locally.")
        q = st.text_input("Search reviews", value="atraso na entrega")
        if st.button("Search") and q:
            try:
                with st.spinner("Loading multilingual model + searching…"):
                    rag = get_rag(str(idx))
                    hits = rag.search(q, k=6)
                for h in hits:
                    st.markdown(f"**{h['review_score']}★** · sim {h['similarity']} — {h['text']}")
            except Exception as exc:
                st.error(f"Search failed: {exc}")
