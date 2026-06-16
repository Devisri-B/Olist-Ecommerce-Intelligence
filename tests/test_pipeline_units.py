"""Fast unit tests that need no downloaded data — safe for CI on every push."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.forecast import mape
from src.nlp.sentiment import clean
from src.recommender.recommender import Recommender, build_cooccurrence, popularity_table


def test_mape_ignores_zero_actuals():
    y = np.array([0, 100, 200])
    yhat = np.array([50, 110, 180])
    # zero actual is skipped, so result is finite and small
    assert mape(y, yhat) < 20


def test_clean_strips_punctuation_and_lowercases():
    assert clean("Produto ÓTIMO!!! 100% recomendo :)") == "produto ótimo recomendo"


def test_cooccurrence_and_recommender():
    items = pd.DataFrame({
        "order_id": ["o1", "o1", "o2", "o2", "o3", "o3", "o4", "o4"],
        "product_id": ["A", "B", "A", "B", "A", "B", "A", "C"],
    })
    cooc = build_cooccurrence(items, min_pair=2)
    assert "A" in cooc and any(b == "B" for b, _ in cooc["A"])

    catalog = pd.DataFrame({
        "product_id": ["A", "B", "C"],
        "category": ["cat1", "cat1", "cat2"],
        "units_sold": [10, 20, 5],
        "avg_review_score": [4.5, 4.0, 3.0],
    })
    pop = popularity_table(catalog)
    rec = Recommender(cooc, pop)
    out = rec.recommend("A", k=2)
    assert len(out) >= 1
    assert all("product_id" in r for r in out)


def test_popularity_prefers_volume_over_single_5star():
    catalog = pd.DataFrame({
        "product_id": ["hi_vol", "one_hit"],
        "category": ["c", "c"],
        "units_sold": [500, 1],
        "avg_review_score": [4.3, 5.0],
    })
    pop = popularity_table(catalog)
    assert pop.iloc[0]["product_id"] == "hi_vol"
