# 🛒 Olist E-Commerce Intelligence

**End-to-end data science, machine learning, forecasting and GenAI on the real
[Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(~100k real orders, 2016–2018).**

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://olist-ecommerce-intelligence.streamlit.app)
[![CI](https://github.com/Devisri-B/Olist-Ecommerce-Intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Devisri-B/Olist-Ecommerce-Intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

###  🔗 Live app: **https://olist-ecommerce-intelligence.streamlit.app**

---

## 🎯 Headline results

| Capability | Result | Where |
|---|---|---|
| **Business KPIs** | R$15.4M GMV · 96,478 orders · R$160 AOV · 8.1% late-delivery rate | `src/analytics/kpis.py` |
| **Low-satisfaction prediction** (flagship ML) | **ROC-AUC 0.752**, PR-AUC 0.48 (3.7× over 12.8% base rate), LightGBM + SHAP | `src/models/satisfaction.py` |
| **Customer segmentation** | RFM + KMeans (k=4, silhouette 0.37); *At-Risk High-Value* = 29% of revenue | `src/segmentation/rfm.py` |
| **Review sentiment (NLP, Portuguese)** | **F1 0.944**, ROC-AUC 0.971 (TF-IDF + LogReg) | `src/nlp/sentiment.py` |
| **Semantic search / RAG (GenAI)** | Multilingual embeddings over 20k reviews, optional LLM grounding | `src/genai/rag.py` |
| **Recommender** (frequently-bought-together) | hit-rate@5 = 0.12 (≈770× random) | `src/recommender/recommender.py` |
| **Revenue forecasting** | Weekly Holt-Winters, **MAPE 33%** (beats seasonal-naive 41%) | `src/models/forecast.py` |
| **Experimentation / causal** | Late delivery → bad-review odds ratio **12.3** (adj.), full power analysis | `src/experiments/ab_test.py` |
| **Serving** | FastAPI service (`/predict`, `/recommend`, `/search`, `/sentiment`) | `src/api/main.py` |
| **App** | [Live interactive Streamlit dashboard](https://olist-ecommerce-intelligence.streamlit.app) | `dashboard/app.py` |

**⭐ Standout business insight:** late deliveries carry a **5.9× higher bad-review
rate** (54% vs 9%), and this survives confound adjustment (odds ratio 12.3) — a
concrete, actionable target for a proactive customer-service program.

---

## Main Features
- SQL-style aggregations in pandas, KPI/cohort/retention analysis, executive dashboard, clear storytelling with figures 
- Hypothesis testing (two-proportion z-test, effect size, CIs), power/sample-size, logistic causal adjustment, RFM & clustering, forecasting 
- Reproducible pipeline, leakage-aware features, sklearn `Pipeline` + LightGBM, MLflow tracking, FastAPI serving, Docker, CI, tests 
- Sentence-transformer embeddings, vector search, RAG with optional LLM (Anthropic/OpenAI), multilingual NLP 

---

## 🏗️ Architecture

```
Kaggle (real data)  ─►  src/data/            download + feature engineering
                              │
        ┌─────────────────────┼──────────────────────────────┐
        ▼                     ▼                                ▼
  data/processed/*.parquet  models/*.joblib             reports/*.json + figures
  (7 modelling tables)      (trained artifacts)          (metrics & charts)
        │                     │
        ▼                     ▼
  Streamlit dashboard    FastAPI service ──► Docker ──► CI (GitHub Actions)
```

Analytical modules (each runnable as `python -m src.<module>`):

```
src/
├── data/          download.py · build_features.py      (ingest + 7 feature tables)
├── analytics/     kpis.py                                (Data-Analyst KPIs + cohorts)
├── segmentation/  rfm.py                                 (RFM + KMeans)
├── models/        satisfaction.py · forecast.py         (classification · time series)
├── recommender/   recommender.py                         (item-item co-occurrence)
├── nlp/           sentiment.py                            (Portuguese review sentiment)
├── genai/         rag.py                                  (embeddings + semantic search + RAG)
├── experiments/   ab_test.py                              (hypothesis test + power + causal)
└── api/           main.py                                 (FastAPI serving)
```

---

## 🚀 Quickstart

```bash
# 0. Python 3.10+; put your Kaggle token at ~/.kaggle/kaggle.json
pip install -r requirements.txt

# 1. Download real data + build all feature tables + train every model
python scripts/run_pipeline.py          # add --fast to skip the GenAI embedding step

# 2. Serve the models
uvicorn src.api.main:app --reload       # http://localhost:8000/docs

# 3. Explore interactively
streamlit run dashboard/app.py

# 4. Tests / lint
pytest
ruff check src tests
```

`make help` lists shortcuts (`make data`, `make pipeline`, `make api`, `make dashboard`).

### Example API calls

```bash
# Low-satisfaction risk for a very-late order
curl -X POST localhost:8000/predict/satisfaction -H 'Content-Type: application/json' \
  -d '{"product_value":120,"freight_value":18,"order_value":138,"delivery_days":40,
       "estimated_days":15,"delivery_delay_days":25,"is_late":1,"payment_type":"credit_card",
       "customer_state":"SP"}'
# -> {"low_review_probability": 0.78, "risk_flag": true, ...}

# Semantic search over real reviews
curl "localhost:8000/search/reviews?q=atraso%20na%20entrega&k=3"
```

---

## 📊 Selected figures

| Monthly GMV | RFM segments | SHAP drivers of bad reviews |
|---|---|---|
| ![gmv](reports/figures/01_monthly_gmv.png) | ![seg](reports/figures/05_rfm_segments.png) | ![shap](reports/figures/06_shap_importance.png) |

| Cohort retention | Precision–Recall | Weekly forecast |
|---|---|---|
| ![cohort](reports/figures/04_cohort_retention.png) | ![pr](reports/figures/07_pr_curve.png) | ![fc](reports/figures/08_forecast.png) |

---

## 🔬 Notable engineering & modelling decisions

- **Honest target selection.** Olist is ~97% one-time buyers, so a classic
  repeat-purchase *churn* label is degenerate (98% positive). I pivoted the
  flagship supervised task to **predicting low-satisfaction orders** (1–2★), which
  is genuinely imbalanced (~13%), business-relevant, and learnable.
- **Leakage control.** The satisfaction model only uses signals available at/near
  purchase time; `review_score` (the label source) is asserted out of the feature
  set by a unit test.
- **Correct customer identity.** Uses `customer_unique_id`, not the per-order
  `customer_id`, to measure repeat behaviour (a common Olist pitfall).
- **Truncation-aware forecasting.** The dataset's final weeks are cut mid-stream;
  the forecaster trims the incomplete tail and reports against a seasonal-naive
  baseline instead of over-claiming.
- **Runs offline by default.** Embeddings are local (sentence-transformers); the
  RAG answer layer only calls an LLM if `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` is set.

---

## 🧰 Tech stack

`pandas` · `scikit-learn` · `LightGBM` · `XGBoost` · `statsmodels` · `SHAP` ·
`sentence-transformers` · `NLTK` · `MLflow` · `FastAPI` · `Streamlit` · `Plotly` ·
`pytest` · `ruff` · `Docker` · `GitHub Actions`

---

*Built by Devisri Bandaru*
