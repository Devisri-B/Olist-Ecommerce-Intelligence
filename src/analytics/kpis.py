"""Data-analyst layer: headline business KPIs, cohort retention, and figures.

Answers the questions a growth / category analyst is asked on day one:
  * How much GMV did we do, and how is it trending?
  * Which states and categories drive revenue?
  * How does delivery performance relate to customer satisfaction?
  * What does monthly customer retention look like (cohorts)?

Usage:
    python -m src.analytics.kpis
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger
from src.utils.viz import PALETTE, save, set_style

log = get_logger("analytics.kpis")


def _load():
    om = pd.read_parquet(config.PROCESSED_DIR / "order_master.parquet")
    return om[om["order_status"] == "delivered"].copy()


def headline_kpis(om: pd.DataFrame) -> dict:
    gmv = float(om["order_value"].sum())
    kpis = {
        "gross_merchandise_value_brl": round(gmv, 2),
        "orders": int(om["order_id"].nunique()),
        "unique_customers": int(om["customer_unique_id"].nunique()),
        "avg_order_value_brl": round(float(om["order_value"].mean()), 2),
        "median_delivery_days": round(float(om["delivery_days"].median()), 1),
        "late_delivery_rate_pct": round(100 * float(om["is_late"].mean()), 2),
        "avg_freight_pct_of_order": round(
            100 * float((om["freight_value"] / om["order_value"]).replace([np.inf], np.nan).mean()), 2),
        "date_range": [str(om["order_purchase_timestamp"].min().date()),
                       str(om["order_purchase_timestamp"].max().date())],
    }
    return kpis


def satisfaction_vs_delivery(om: pd.DataFrame) -> dict:
    """Late deliveries crush review scores — quantify it for the business."""
    rev = pd.read_parquet(config.PROCESSED_DIR / "order_model.parquet")
    on_time = rev[rev["is_late"] == 0]["low_review"].mean()
    late = rev[rev["is_late"] == 1]["low_review"].mean()
    return {
        "low_review_rate_on_time_pct": round(100 * float(on_time), 2),
        "low_review_rate_late_pct": round(100 * float(late), 2),
        "late_delivery_lift_x": round(float(late / on_time), 2),
    }


def _fig_monthly_gmv(om, figs):
    import matplotlib.pyplot as plt
    m = om.groupby("order_month")["order_value"].sum().sort_index()
    m = m.iloc[1:-1]  # trim partial first/last months
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(range(len(m)), m.values / 1000, marker="o", color=PALETTE[0])
    ax.set_xticks(range(len(m)))
    ax.set_xticklabels(m.index, rotation=45, ha="right", fontsize=7)
    ax.set_title("Monthly GMV (R$ thousands)")
    ax.set_ylabel("GMV (R$k)")
    return save(fig, "01_monthly_gmv.png", figs)


def _fig_top_categories(figs):
    cat = pd.read_parquet(config.PROCESSED_DIR / "product_catalog.parquet")
    top = cat.groupby("category")["revenue"].sum().nlargest(12).sort_values()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(top.index, top.values / 1000, color=PALETTE[1])
    ax.set_title("Top 12 categories by revenue (R$k)")
    ax.set_xlabel("Revenue (R$k)")
    return save(fig, "02_top_categories.png", figs)


def _fig_state_map(om, figs):
    import matplotlib.pyplot as plt
    st = om.groupby("customer_state")["order_value"].sum().nlargest(12).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(st.index, st.values / 1000, color=PALETTE[4])
    ax.set_title("Top 12 states by GMV (R$k)")
    ax.set_xlabel("GMV (R$k)")
    return save(fig, "03_gmv_by_state.png", figs)


def cohort_retention(om: pd.DataFrame, figs) -> pd.DataFrame:
    """Monthly acquisition cohorts x months-since-first-order retention heatmap."""
    import matplotlib.pyplot as plt

    df = om.dropna(subset=["order_purchase_timestamp"]).copy()
    first = df.groupby("customer_unique_id")["order_purchase_timestamp"].min().rename("first")
    df = df.join(first, on="customer_unique_id")
    df["cohort"] = df["first"].dt.to_period("M")
    df["period"] = ((df["order_purchase_timestamp"].dt.to_period("M")
                     - df["cohort"]).apply(lambda x: x.n))

    sizes = df.groupby("cohort")["customer_unique_id"].nunique()
    pivot = (df.groupby(["cohort", "period"])["customer_unique_id"].nunique()
             .unstack("period"))
    retention = pivot.divide(sizes, axis=0)
    # Keep a readable window.
    retention = retention.iloc[:, :7]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(retention.fillna(0).values, cmap="Blues", aspect="auto", vmax=0.05)
    ax.set_xticks(range(retention.shape[1]))
    ax.set_xticklabels([f"M{c}" for c in retention.columns])
    ax.set_yticks(range(retention.shape[0]))
    ax.set_yticklabels([str(i) for i in retention.index], fontsize=6)
    ax.set_title("Cohort retention (share of cohort ordering in month N)")
    fig.colorbar(im, ax=ax, shrink=0.6)
    save(fig, "04_cohort_retention.png", figs)
    return retention


def run() -> dict:
    set_style()
    om = _load()
    figs = config.FIGURES_DIR

    kpis = headline_kpis(om)
    kpis["satisfaction_vs_delivery"] = satisfaction_vs_delivery(om)

    _fig_monthly_gmv(om, figs)
    _fig_top_categories(figs)
    _fig_state_map(om, figs)
    cohort_retention(om, figs)

    out = config.REPORTS_DIR / "kpis.json"
    out.write_text(json.dumps(kpis, indent=2))
    log.info("KPIs -> %s", out)
    log.info("GMV R$%.1fM | AOV R$%.0f | late rate %.1f%% | late-order bad-review lift %.1fx",
             kpis["gross_merchandise_value_brl"] / 1e6, kpis["avg_order_value_brl"],
             kpis["late_delivery_rate_pct"], kpis["satisfaction_vs_delivery"]["late_delivery_lift_x"])
    return kpis


if __name__ == "__main__":
    run()
