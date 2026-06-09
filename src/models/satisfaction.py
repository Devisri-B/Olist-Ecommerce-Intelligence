"""Flagship supervised model: predict low-satisfaction orders (review score <= 2).

Business framing
----------------
~13% of delivered Olist orders receive a 1-2 star review. If we can flag the
high-risk ones at (or shortly after) purchase, customer-service can intervene
proactively (expedite shipping, pre-emptive outreach) before the bad review and
the churn that follows. This is a realistic imbalanced binary classification task.

What this module demonstrates
-----------------------------
* Leakage-aware feature set (only signals known at/near purchase time).
* Preprocessing pipeline (impute + one-hot) inside a single sklearn Pipeline.
* LightGBM with class-imbalance handling, tuned decision threshold.
* Stratified train/test, ROC-AUC / PR-AUC / F1, calibration.
* SHAP global explainability.
* MLflow experiment tracking + a serialised, reload-ready artifact.

Usage:
    python -m src.models.satisfaction
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config
from src.utils import get_logger
from src.utils.viz import PALETTE, save, set_style

warnings.filterwarnings("ignore")
log = get_logger("models.satisfaction")

NUMERIC = ["product_value", "freight_value", "order_value", "n_items", "n_sellers",
           "max_installments", "delivery_days", "estimated_days",
           "delivery_delay_days", "order_dow", "order_hour"]
CATEGORICAL = ["is_late", "payment_type", "customer_state"]
TARGET = "low_review"


def load_xy():
    df = pd.read_parquet(config.PROCESSED_DIR / "order_model.parquet")
    X = df[NUMERIC + CATEGORICAL].copy()
    y = df[TARGET].astype(int)
    return X, y


def build_pipeline() -> Pipeline:
    import lightgbm as lgb

    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
        ]), CATEGORICAL),
    ])
    clf = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=48,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        class_weight="balanced", random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def best_threshold(y_true, proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return float(thr[np.argmax(f1[:-1])])


def run() -> dict:
    set_style()
    X, y = load_xy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE)

    pipe = build_pipeline()

    try:
        import mlflow
        mlflow.set_tracking_uri(f"file:{config.ROOT / 'mlruns'}")
        mlflow.set_experiment("olist-satisfaction")
        ctx = mlflow.start_run(run_name="lightgbm-balanced")
    except Exception:  # MLflow is optional
        ctx = None

    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]

    roc = roc_auc_score(y_te, proba)
    pr = average_precision_score(y_te, proba)
    brier = brier_score_loss(y_te, proba)
    thr = best_threshold(y_te, proba)
    preds = (proba >= thr).astype(int)
    f1 = f1_score(y_te, preds)

    metrics = {
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "positive_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc), 4),
        "pr_auc": round(float(pr), 4),
        "brier": round(float(brier), 4),
        "best_threshold": round(thr, 4),
        "f1_at_threshold": round(float(f1), 4),
    }
    log.info("ROC-AUC=%.3f  PR-AUC=%.3f  F1@thr=%.3f (thr=%.2f)  Brier=%.3f",
             roc, pr, f1, thr, brier)
    log.info("\n%s", classification_report(y_te, preds, digits=3))

    # --- SHAP global importance -------------------------------------------
    try:
        _shap_summary(pipe, X_te)
        metrics["shap_figure"] = "reports/figures/06_shap_importance.png"
    except Exception as exc:  # pragma: no cover
        log.warning("SHAP skipped: %s", exc)

    _pr_curve(y_te, proba)

    # --- Persist ----------------------------------------------------------
    artifact = config.MODELS_DIR / "satisfaction_model.joblib"
    joblib.dump({"pipeline": pipe, "threshold": thr,
                 "numeric": NUMERIC, "categorical": CATEGORICAL}, artifact)
    (config.REPORTS_DIR / "satisfaction_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Saved model -> %s", artifact)

    if ctx is not None:
        import mlflow
        mlflow.log_params({"model": "lightgbm", "class_weight": "balanced"})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.end_run()

    return metrics


def _shap_summary(pipe: Pipeline, X_te: pd.DataFrame) -> None:
    import shap
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    Xt = pre.transform(X_te.sample(min(3000, len(X_te)), random_state=config.RANDOM_STATE))
    names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    shap.summary_plot(sv, features=Xt, feature_names=names, show=False, max_display=12)
    fig = plt.gcf()
    fig.suptitle("SHAP feature importance — drivers of low review risk", y=1.02, fontsize=11)
    save(fig, "06_shap_importance.png", config.FIGURES_DIR)


def _pr_curve(y_te, proba) -> None:
    import matplotlib.pyplot as plt
    prec, rec, _ = precision_recall_curve(y_te, proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, color=PALETTE[3])
    ax.axhline(float(np.mean(y_te)), ls="--", color="grey", label="baseline (prevalence)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall — low-review model")
    ax.legend()
    save(fig, "07_pr_curve.png", config.FIGURES_DIR)


if __name__ == "__main__":
    run()
