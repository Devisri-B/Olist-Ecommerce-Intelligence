"""Product recommender for Olist.

Olist has very few repeat buyers, so user-based collaborative filtering is weak.
We instead build two complementary recommenders that fit the data:

1. **Item-item co-occurrence** ("customers who bought X also bought Y") from
   products appearing together in the same order — a market-basket / FBT engine.
2. **Popularity + quality fallback** (bayesian-adjusted rating x volume) so we can
   always serve cold-start / long-tail products.

Evaluated with a leave-one-out style hit-rate on multi-item orders.

Usage:
    python -m src.recommender.recommender
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import joblib
import numpy as np
import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger("recommender")


def _load_orders_items() -> pd.DataFrame:
    items = pd.read_csv(config.RAW_DIR / config.RAW_FILES["order_items"])
    return items[["order_id", "product_id"]].drop_duplicates()


def build_cooccurrence(items: pd.DataFrame, min_pair: int = 3) -> dict[str, list[tuple[str, int]]]:
    baskets = items.groupby("order_id")["product_id"].apply(list)
    baskets = baskets[baskets.apply(len) > 1]
    pair_counts: dict[str, Counter] = defaultdict(Counter)
    for products in baskets:
        uniq = set(products)
        for a in uniq:
            for b in uniq:
                if a != b:
                    pair_counts[a][b] += 1
    model = {a: [(b, c) for b, c in ctr.most_common() if c >= min_pair]
             for a, ctr in pair_counts.items()}
    model = {a: lst for a, lst in model.items() if lst}
    log.info("co-occurrence model: %d anchor products with >=%d co-purchases",
             len(model), min_pair)
    return model


def popularity_table(catalog: pd.DataFrame, m: int = 30) -> pd.DataFrame:
    """Bayesian-adjusted quality score so low-volume 5-star items don't dominate."""
    c = catalog.copy()
    prior = c["avg_review_score"].mean()
    v = c["units_sold"].clip(lower=0)
    r = c["avg_review_score"].fillna(prior)
    c["score"] = (v / (v + m)) * r + (m / (v + m)) * prior
    c["popularity"] = c["score"] * np.log1p(c["units_sold"])
    return c.sort_values("popularity", ascending=False)


class Recommender:
    def __init__(self, cooc, pop_df):
        self.cooc = cooc
        self.pop = pop_df
        self.pop_ids = pop_df["product_id"].tolist()
        self._cat = pop_df.set_index("product_id")["category"].to_dict()

    def recommend(self, product_id: str, k: int = 5) -> list[dict]:
        recs = [pid for pid, _ in self.cooc.get(product_id, [])][:k]
        if len(recs) < k:  # fall back to same-category popular items
            cat = self._cat.get(product_id)
            extra = self.pop[(self.pop["category"] == cat)
                             & (self.pop["product_id"] != product_id)]["product_id"].tolist()
            for pid in extra:
                if pid not in recs and pid != product_id:
                    recs.append(pid)
                if len(recs) >= k:
                    break
        return [{"product_id": pid, "category": self._cat.get(pid, "unknown")} for pid in recs[:k]]

    def popular(self, k: int = 10) -> list[str]:
        return self.pop_ids[:k]


def evaluate_hit_rate(model: Recommender, items: pd.DataFrame, k: int = 5,
                      max_orders: int = 5000) -> float:
    baskets = items.groupby("order_id")["product_id"].apply(list)
    baskets = baskets[baskets.apply(lambda x: len(set(x)) > 1)]
    baskets = baskets.sample(min(max_orders, len(baskets)), random_state=config.RANDOM_STATE)
    hits = total = 0
    rng = np.random.default_rng(config.RANDOM_STATE)
    for products in baskets:
        uniq = list(set(products))
        held = uniq[rng.integers(len(uniq))]
        seed = [p for p in uniq if p != held][0]
        recs = {r["product_id"] for r in model.recommend(seed, k=k)}
        hits += int(held in recs)
        total += 1
    hr = hits / max(total, 1)
    log.info("hit-rate@%d = %.3f over %d held-out baskets", k, hr, total)
    return hr


def run() -> dict:
    items = _load_orders_items()
    catalog = pd.read_parquet(config.PROCESSED_DIR / "product_catalog.parquet")
    cooc = build_cooccurrence(items)
    pop = popularity_table(catalog)
    model = Recommender(cooc, pop)

    hr = evaluate_hit_rate(model, items)
    joblib.dump({"cooccurrence": cooc,
                 "popularity": pop[["product_id", "category", "popularity"]]},
                config.MODELS_DIR / "recommender.joblib")
    metrics = {"anchors": len(cooc), "hit_rate_at_5": round(float(hr), 4),
               "random_baseline": round(5 / catalog["product_id"].nunique(), 6)}
    (config.REPORTS_DIR / "recommender_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Recommender saved. hit-rate@5=%.3f vs random %.5f",
             hr, metrics["random_baseline"])
    return metrics


if __name__ == "__main__":
    run()
