"""Review sentiment analysis on real Portuguese Olist reviews.

Two-track approach:
  * A fast, deployable **TF-IDF + Logistic Regression** classifier trained on the
    review text (Portuguese) with the star-derived sentiment label. This is the
    model we actually serve — cheap, interpretable, strong baseline.
  * Top positive/negative n-grams surfaced from the linear model weights, which
    doubles as a "voice of customer" theme extractor for the analytics team.

Usage:
    python -m src.nlp.sentiment
"""
from __future__ import annotations

import json
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from src import config
from src.utils import get_logger

warnings.filterwarnings("ignore")
log = get_logger("nlp.sentiment")

# A small Portuguese stop-word list (avoids an external download in CI).
PT_STOP = ("a o e de da do em um uma que para com nao não os as dos das no na "
           "por se me ja já mais muito meu minha ao aos eu ele ela isso este "
           "esta esse essa como mas foi ser tem the").split()


def clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zà-ú\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_labelled() -> pd.DataFrame:
    df = pd.read_parquet(config.PROCESSED_DIR / "reviews_clean.parquet")
    df = df[(df["comment_len"] > 0) & (df["sentiment"] != "neutral")].copy()
    df["text"] = df["review_comment_message"].map(clean)
    df = df[df["text"].str.len() > 3]
    df["label"] = (df["sentiment"] == "positive").astype(int)
    return df


def run() -> dict:
    df = load_labelled()
    log.info("Training on %d labelled reviews (%.1f%% positive)",
             len(df), 100 * df["label"].mean())

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"],
        random_state=config.RANDOM_STATE)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=40000,
                          stop_words=PT_STOP)
    Xtr = vec.fit_transform(X_tr)
    Xte = vec.transform(X_te)
    clf = LogisticRegression(max_iter=1000, C=4.0, class_weight="balanced")
    clf.fit(Xtr, y_tr)

    proba = clf.predict_proba(Xte)[:, 1]
    preds = (proba >= 0.5).astype(int)
    from sklearn.metrics import roc_auc_score
    metrics = {
        "n_reviews": int(len(df)),
        "positive_rate": round(float(df["label"].mean()), 4),
        "f1": round(float(f1_score(y_te, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
    }
    log.info("\n%s", classification_report(y_te, preds, digits=3))

    # Voice-of-customer: strongest signed n-grams.
    names = np.array(vec.get_feature_names_out())
    coef = clf.coef_[0]
    metrics["top_positive_terms"] = names[np.argsort(coef)[-15:]][::-1].tolist()
    metrics["top_negative_terms"] = names[np.argsort(coef)[:15]].tolist()

    joblib.dump({"vectorizer": vec, "classifier": clf}, config.MODELS_DIR / "sentiment_model.joblib")
    (config.REPORTS_DIR / "sentiment_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Sentiment F1=%.3f ROC-AUC=%.3f | top-neg: %s",
             metrics["f1"], metrics["roc_auc"], metrics["top_negative_terms"][:5])
    return metrics


if __name__ == "__main__":
    run()
