"""Customer segmentation: RFM scoring + KMeans clustering.

Produces an actionable segment per customer ("Champions", "At-Risk", ...) plus a
data-driven KMeans clustering on standardised R/F/M for comparison. Output feeds
the dashboard and CRM-style targeting.

Usage:
    python -m src.segmentation.rfm
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.utils import get_logger
from src.utils.viz import PALETTE, save, set_style

log = get_logger("segmentation.rfm")


def rfm_scores(cust: pd.DataFrame) -> pd.DataFrame:
    df = cust.copy()
    # Quintile scores. Recency is reversed (recent = high score).
    df["R"] = pd.qcut(df["recency_days"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    # Frequency is heavily tied at 1 → rank then bin to avoid duplicate edges.
    df["F"] = pd.qcut(df["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["M"] = pd.qcut(df["monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["rfm_score"] = df["R"] + df["F"] + df["M"]
    return df


def label_segment(row) -> str:
    r, f, m = row["R"], row["F"], row["M"]
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 4 and m >= 3:
        return "Loyal / High-Value"
    if r >= 4:
        return "Recent / Promising"
    if r <= 2 and m >= 4:
        return "At-Risk High-Value"
    if r <= 2:
        return "Hibernating"
    return "Needs Attention"


def kmeans_segments(df: pd.DataFrame, k_range=range(3, 8)) -> tuple[pd.DataFrame, dict]:
    X = df[["recency_days", "frequency", "monetary"]].copy()
    # Log-transform skewed monetary/frequency before scaling.
    X["monetary"] = np.log1p(X["monetary"])
    X["frequency"] = np.log1p(X["frequency"])
    Xs = StandardScaler().fit_transform(X)

    scores = {}
    best_k, best_sil, best_model = None, -1, None
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
        labels = km.fit_predict(Xs)
        sil = silhouette_score(Xs, labels, sample_size=10000,
                               random_state=config.RANDOM_STATE)
        scores[k] = round(float(sil), 4)
        if sil > best_sil:
            best_k, best_sil, best_model = k, sil, km

    df["kmeans_cluster"] = best_model.predict(Xs)
    log.info("KMeans best k=%d (silhouette=%.3f) | grid=%s", best_k, best_sil, scores)
    return df, {"best_k": best_k, "silhouette": round(best_sil, 4), "grid": scores}


def run() -> dict:
    set_style()
    cust = pd.read_parquet(config.PROCESSED_DIR / "customer_features.parquet")
    df = rfm_scores(cust)
    df["segment"] = df.apply(label_segment, axis=1)
    df, km_meta = kmeans_segments(df)

    summary = (
        df.groupby("segment")
        .agg(customers=("customer_unique_id", "count"),
             avg_recency=("recency_days", "mean"),
             avg_frequency=("frequency", "mean"),
             avg_monetary=("monetary", "mean"),
             total_monetary=("monetary", "sum"))
        .sort_values("total_monetary", ascending=False)
    )
    summary["revenue_share_pct"] = (100 * summary["total_monetary"]
                                    / summary["total_monetary"].sum()).round(2)

    # Figure: segment sizes vs revenue share.
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    s = summary.sort_values("total_monetary")
    ax.barh(s.index, s["revenue_share_pct"], color=PALETTE[2])
    ax.set_title("Revenue share by RFM segment (%)")
    ax.set_xlabel("Share of total revenue (%)")
    save(fig, "05_rfm_segments.png", config.FIGURES_DIR)

    out = df[["customer_unique_id", "recency_days", "frequency", "monetary",
              "R", "F", "M", "rfm_score", "segment", "kmeans_cluster"]]
    out.to_parquet(config.PROCESSED_DIR / "customer_segments.parquet", index=False)

    meta = {
        "n_customers": int(len(df)),
        "segments": json.loads(summary.round(2).reset_index().to_json(orient="records")),
        "kmeans": km_meta,
    }
    (config.REPORTS_DIR / "segments.json").write_text(json.dumps(meta, indent=2))
    log.info("Segments written. Top segment by revenue: %s (%.1f%% of revenue)",
             summary.index[0], summary["revenue_share_pct"].iloc[0])
    return meta


if __name__ == "__main__":
    run()
