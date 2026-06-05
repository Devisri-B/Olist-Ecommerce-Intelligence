"""Turn the 9 raw Olist tables into modelling-ready datasets.

Outputs (parquet) written to data/processed/:
    order_master.parquet      one row per order, enriched (analytics + forecasting)
    customer_features.parquet one row per unique customer (RFM + behaviour)
    order_model.parquet       order-level table with the low-satisfaction target (ML)
    reviews_clean.parquet     cleaned review text with sentiment label (NLP)
    daily_sales.parquet       daily revenue / order counts (time-series forecasting)
    product_catalog.parquet   product-level catalogue with english categories (recommender/RAG)

Design notes
------------
* Customers are identified by ``customer_unique_id`` (the ``customer_id`` field is
  per-order and cannot be used to detect repeat buyers — a classic Olist gotcha).
* ``order_purchase_timestamp`` is the event clock. The recency "snapshot" is the day
  after the last purchase in the data, so recency is meaningful despite the dataset
  ending in 2018.
* Only orders with status ``delivered`` and a valid purchase timestamp feed the
  revenue and satisfaction features.

Usage:
    python -m src.data.build_features
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger("data.build_features")


# --------------------------------------------------------------------------- #
# Loading                                                                      #
# --------------------------------------------------------------------------- #
def _read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(config.RAW_DIR / config.RAW_FILES[name], **kw)


def load_raw() -> dict[str, pd.DataFrame]:
    log.info("Loading raw CSVs ...")
    date_cols = [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    orders = _read("orders", parse_dates=date_cols)
    reviews = _read("reviews", parse_dates=["review_creation_date", "review_answer_timestamp"])
    return {
        "orders": orders,
        "customers": _read("customers"),
        "order_items": _read("order_items", parse_dates=["shipping_limit_date"]),
        "payments": _read("payments"),
        "reviews": reviews,
        "products": _read("products"),
        "sellers": _read("sellers"),
        "category_translation": _read("category_translation"),
    }


# --------------------------------------------------------------------------- #
# Order master                                                                 #
# --------------------------------------------------------------------------- #
def build_order_master(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = raw["orders"].copy()
    items = raw["order_items"]
    payments = raw["payments"]
    customers = raw["customers"]

    # Order economics from items.
    item_agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        product_value=("price", "sum"),
        freight_value=("freight_value", "sum"),
    ).reset_index()
    item_agg["order_value"] = item_agg["product_value"] + item_agg["freight_value"]

    pay_agg = payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        payment_type=("payment_type", lambda s: s.mode().iat[0] if not s.mode().empty else "unknown"),
    ).reset_index()

    df = (
        orders
        .merge(customers[["customer_id", "customer_unique_id", "customer_state", "customer_city"]],
               on="customer_id", how="left")
        .merge(item_agg, on="order_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
    )

    # Delivery performance.
    df["delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    df["estimated_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    df["delivery_delay_days"] = df["delivery_days"] - df["estimated_days"]
    df["is_late"] = (df["delivery_delay_days"] > 0).astype("Int64")

    # Time parts for analytics.
    ts = df["order_purchase_timestamp"]
    df["order_date"] = ts.dt.date
    df["order_year"] = ts.dt.year
    df["order_month"] = ts.dt.to_period("M").astype(str)
    df["order_dow"] = ts.dt.dayofweek
    df["order_hour"] = ts.dt.hour

    log.info("order_master: %d orders", len(df))
    return df


# --------------------------------------------------------------------------- #
# Customer features (RFM + behaviour)                                          #
# --------------------------------------------------------------------------- #
def build_customer_features(order_master: pd.DataFrame) -> pd.DataFrame:
    delivered = order_master[
        (order_master["order_status"] == "delivered")
        & order_master["order_purchase_timestamp"].notna()
        & order_master["order_value"].notna()
    ].copy()

    snapshot = delivered["order_purchase_timestamp"].max() + pd.Timedelta(
        days=config.SNAPSHOT_OFFSET_DAYS
    )
    log.info("Snapshot date for recency: %s", snapshot.date())

    g = delivered.groupby("customer_unique_id")
    feats = g.agg(
        recency_days=("order_purchase_timestamp", lambda s: (snapshot - s.max()).days),
        first_purchase=("order_purchase_timestamp", "min"),
        last_purchase=("order_purchase_timestamp", "max"),
        frequency=("order_id", "nunique"),
        monetary=("order_value", "sum"),
        avg_order_value=("order_value", "mean"),
        total_items=("n_items", "sum"),
        avg_freight=("freight_value", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
        late_rate=("is_late", "mean"),
        avg_installments=("max_installments", "mean"),
        top_state=("customer_state", lambda s: s.mode().iat[0] if not s.mode().empty else "NA"),
    ).reset_index()

    feats["tenure_days"] = (feats["last_purchase"] - feats["first_purchase"]).dt.days
    feats["is_repeat_buyer"] = (feats["frequency"] > 1).astype(int)

    # NOTE: Olist is dominated by one-time buyers (~3% ever purchase twice), so a
    # classic repeat-purchase "churn" label is degenerate. We therefore keep
    # customer features for RFM/segmentation only, and do supervised learning at
    # the ORDER level (see build_order_model / models.satisfaction).
    log.info("customer_features: %d customers | repeat-buyer rate %.1f%% | median monetary R$%.0f",
             len(feats), 100 * feats["is_repeat_buyer"].mean(), feats["monetary"].median())
    return feats


def build_order_model(order_master: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    """Order-level supervised table: predict low-satisfaction (<=2 star) orders."""
    review_score = (
        reviews.sort_values("review_creation_date")
        .groupby("order_id")["review_score"].last().reset_index()
    )
    df = order_master.merge(review_score, on="order_id", how="inner")
    df = df[(df["order_status"] == "delivered") & df["order_value"].notna()].copy()

    df["low_review"] = (df["review_score"] <= config.LOW_REVIEW_THRESHOLD).astype(int)

    feature_cols = [
        "product_value", "freight_value", "order_value", "n_items", "n_sellers",
        "max_installments", "delivery_days", "estimated_days", "delivery_delay_days",
        "is_late", "order_dow", "order_hour", "payment_type", "customer_state",
    ]
    keep = ["order_id", "review_score", "low_review", *feature_cols]
    df = df[keep].dropna(subset=["delivery_days", "order_value"]).reset_index(drop=True)

    log.info("order_model: %d delivered+reviewed orders | low-review rate %.1f%%",
             len(df), 100 * df["low_review"].mean())
    return df


# --------------------------------------------------------------------------- #
# Reviews (NLP)                                                                 #
# --------------------------------------------------------------------------- #
def build_reviews(raw: dict[str, pd.DataFrame], order_master: pd.DataFrame) -> pd.DataFrame:
    reviews = raw["reviews"].copy()
    reviews["review_comment_message"] = reviews["review_comment_message"].fillna("").str.strip()
    reviews["comment_len"] = reviews["review_comment_message"].str.len()

    def to_sentiment(score: int) -> str:
        for label, (lo, hi) in config.SENTIMENT_BINS.items():
            if lo <= score <= hi:
                return label
        return "neutral"

    reviews["sentiment"] = reviews["review_score"].map(to_sentiment)

    # Attach product category (majority category of the order) for slice-and-dice.
    order_cat = order_master[["order_id", "order_month", "customer_state"]]
    reviews = reviews.merge(order_cat, on="order_id", how="left")

    log.info("reviews_clean: %d reviews | %d with text | sentiment mix %s",
             len(reviews), int((reviews["comment_len"] > 0).sum()),
             reviews["sentiment"].value_counts(normalize=True).round(2).to_dict())
    return reviews


# --------------------------------------------------------------------------- #
# Daily sales (forecasting)                                                     #
# --------------------------------------------------------------------------- #
def build_daily_sales(order_master: pd.DataFrame) -> pd.DataFrame:
    # Demand series = revenue by PURCHASE date across all non-cancelled orders.
    # (Filtering on 'delivered' biases the tail because recently-purchased orders
    #  have not been delivered yet at the data snapshot.)
    valid = order_master[
        (order_master["order_status"] != "canceled")
        & order_master["order_purchase_timestamp"].notna()
        & order_master["order_value"].notna()
    ].copy()
    daily = (
        valid.set_index("order_purchase_timestamp")
        .resample("D")
        .agg(revenue=("order_value", "sum"), orders=("order_id", "nunique"))
        .reset_index()
        .rename(columns={"order_purchase_timestamp": "date"})
    )
    daily["date"] = daily["date"].dt.normalize()
    daily = daily[daily["revenue"] > 0].reset_index(drop=True)
    log.info("daily_sales: %d days (%s .. %s)", len(daily),
             daily["date"].min().date(), daily["date"].max().date())
    return daily


# --------------------------------------------------------------------------- #
# Product catalogue (recommender + RAG)                                         #
# --------------------------------------------------------------------------- #
def build_product_catalog(raw: dict[str, pd.DataFrame], order_master: pd.DataFrame) -> pd.DataFrame:
    products = raw["products"].copy()
    trans = raw["category_translation"]
    products = products.merge(trans, on="product_category_name", how="left")
    products["category"] = products["product_category_name_english"].fillna(
        products["product_category_name"]).fillna("unknown")

    items = raw["order_items"]
    sales = items.groupby("product_id").agg(
        units_sold=("order_item_id", "count"),
        revenue=("price", "sum"),
        avg_price=("price", "mean"),
    ).reset_index()

    # Average review score per product (join reviews -> items -> product).
    rev = raw["reviews"][["order_id", "review_score"]]
    prod_rev = (
        items[["order_id", "product_id"]].merge(rev, on="order_id", how="inner")
        .groupby("product_id")["review_score"].mean().reset_index()
        .rename(columns={"review_score": "avg_review_score"})
    )

    catalog = (
        products.merge(sales, on="product_id", how="left")
        .merge(prod_rev, on="product_id", how="left")
    )
    catalog["units_sold"] = catalog["units_sold"].fillna(0).astype(int)
    log.info("product_catalog: %d products | %d categories",
             len(catalog), catalog["category"].nunique())
    return catalog


# --------------------------------------------------------------------------- #
# Orchestration                                                                 #
# --------------------------------------------------------------------------- #
def build_all() -> dict[str, pd.DataFrame]:
    raw = load_raw()
    order_master = build_order_master(raw)
    reviews_clean = build_reviews(raw, order_master)
    outputs = {
        "order_master": order_master,
        "customer_features": build_customer_features(order_master),
        "reviews_clean": reviews_clean,
        "order_model": build_order_model(order_master, reviews_clean),
        "daily_sales": build_daily_sales(order_master),
        "product_catalog": build_product_catalog(raw, order_master),
    }
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in outputs.items():
        path = config.PROCESSED_DIR / f"{name}.parquet"
        df.to_parquet(path, index=False)
        log.info("wrote %s (%d rows, %d cols)", path.name, len(df), df.shape[1])
    return outputs


if __name__ == "__main__":
    build_all()
