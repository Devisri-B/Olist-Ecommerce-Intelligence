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

## 🧰 Tech Stack

`Python` · `LightGBM` · `XGBoost` · `Scikit-learn` · `CUPED` · `CausalML (S/T/X-Learner)` · `Doubly Robust AIPW` · `Propensity Score Matching` · `Statsmodels` · `SHAP` · `FastAPI` · `Streamlit` · `Plotly` · `Sentence-Transformers` · `Pytest` · `Docker` · `GitHub Actions`

---

> **Operational Insight:** Late deliveries carry a **5.9× higher bad-review rate** (54% vs 9%). Using **Doubly Robust AIPW Estimation**, I isolated a statistically significant causal Average Treatment Effect (ATE) of **+35.2% [32.1%, 38.3%]** ($p < 10^{-15}$) after removing confounding bias from freight costs, shipping distance, and order values.

---

## 💼 Business Impact & Technical Highlights

| Core Pillar | Traditional / Naive Approach | Enterprise Causal Solution | Business & Engineering Impact |
|---|---|---|---|
| **Promotional Campaign Optimization** | Targeting high-conversion users (wasted discount spend on organic buyers) | **Uplift Modeling (CATE Meta-Learners)** targeting only *Persuadables* | Maximizes net marketing ROI and eliminates gross margin erosion on *Sure Things* |
| **A/B Testing Velocity** | Multi-week test duration to achieve statistical power | **CUPED Variance Reduction** utilizing pre-experiment covariates | Shrinks variance by $\rho^2$, cutting test duration and required sample size by **30–50%** |
| **Continuous Experiment Monitoring** | False positive inflation / p-hacking from continuous dashboard inspection | **mSPRT (Mixture Sequential Probability Ratio Test)** | Mathematically valid anytime-stopping boundary ($1/\alpha = 20$) with zero Type I error inflation |
| **Operational Policy Evaluation** | Misleading correlations between delivery delays and customer review scores | **Doubly Robust AIPW & Propensity Score Matching (PSM)** | Controls for multi-variable confounding (freight, price, items, distance), isolating true causal ATE (+35.2%) |
| **Production Model Reliability** | Undetected distribution shift causing silent model degradation | **Automated Drift Monitoring (PSI & Wasserstein)** + TreeSHAP | Real-time traffic-light alerting (Green/Amber/Red) and transparent decision explainability |

---

## 🏛️ System Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               Enterprise Causal Inference & Experimentation Decision Platform          │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
        ┌───────────────────────────────────┼────────────────────────────────────┐
        ▼                                   ▼                                    ▼
1. Rigorous A/B Testing & CUPED       2. Uplift Modeling (CausalML)       3. Causal Inference & Observational
───────────────────────────────       ─────────────────────────────       ───────────────────────────────────
• Power analysis & sample sizing      • T-Learner / X-Learner (CausalML)  • Propensity Score Matching & IPW
• CUPED variance reduction using      • Segments: Persuadables vs.        • Doubly Robust Estimation (AIPW)
  pre-experiment covariates             Sure Things vs. Sleeping Dogs     • Standardized Mean Difference balance
• Sequential testing & mSPRT          • Qini curves & AUUC evaluation     • Policy simulation & ROI calculator
```

### Module Breakdown:
```
src/
├── causal/          cuped.py · uplift.py · observational.py · monitoring.py · engine.py
├── data/            download.py · build_features.py (7 feature tables)
├── analytics/       kpis.py                         (Data-Analyst KPIs + cohorts)
├── segmentation/    rfm.py                          (RFM + KMeans)
├── models/          satisfaction.py · forecast.py   (classification · time series)
├── recommender/     recommender.py                  (item-item co-occurrence)
├── nlp/             sentiment.py                    (Portuguese review sentiment)
├── genai/           rag.py                          (embeddings + semantic search + RAG)
├── experiments/     ab_test.py                      (hypothesis test + power analysis)
└── api/             main.py                         (FastAPI serving with /causal routes)
```

---

## 🚀 Quickstart

```bash
# 0. Python 3.10+; put your Kaggle token at ~/.kaggle/kaggle.json
pip install -r requirements.txt

# 1. Download real data + build feature tables + train all models + run Causal Engine
python scripts/run_pipeline.py          # full run (add --fast to skip GenAI embedding)

# Or run the Causal Decision Engine standalone:
python scripts/run_causal_engine.py

# 2. Serve the models & Causal Decision API
uvicorn src.api.main:app --reload       # http://localhost:8000/docs

# 3. Explore interactively via the Decision Platform dashboard
streamlit run dashboard/app.py

# 4. Tests / lint
pytest
ruff check src tests
```

`make help` lists shortcuts (`make data`, `make pipeline`, `make api`, `make dashboard`).

### Example API calls

```bash
# 1. Causal Uplift: Score individual customer CATE and optimal business action
curl -X POST localhost:8000/causal/uplift/score -H 'Content-Type: application/json' \
  -d '{"recency_days":120,"frequency":2,"monetary":180,"avg_order_value":90,
       "avg_delivery_days":11,"late_rate":0.05,"avg_installments":2,"tenure_days":240,"is_repeat_buyer":1}'
# -> {"predicted_cate": 0.165, "uplift_quadrant": "Persuadables",
#     "recommended_action": "TARGET: High incremental return. Send promotional discount."}

# 2. A/B Testing: CUPED variance reduction & runtime savings calculator
curl -X POST localhost:8000/causal/cuped/simulate -H 'Content-Type: application/json' \
  -d '{"baseline_mean":100,"baseline_std":40,"correlation":0.65,"mde_rel":0.05}'
# -> {"raw_required_n_per_arm": 8016, "cuped_required_n_per_arm": 4629, "sample_reduction_pct": 42.25}

# 3. Production Data Drift: Population Stability Index (PSI) & Wasserstein check
curl -X POST localhost:8000/causal/drift/check -H 'Content-Type: application/json' \
  -d '{"reference_sample": [10, 12, 14, 11, 13], "target_sample": [25, 30, 28, 26, 32]}'
# -> {"psi": 1.48, "wasserstein_distance": 16.2, "status": "RED", "action_required": true}

# 4. Low-satisfaction risk for a very-late order
curl -X POST localhost:8000/predict/satisfaction -H 'Content-Type: application/json' \
  -d '{"product_value":120,"freight_value":18,"order_value":138,"delivery_days":40,
       "estimated_days":15,"delivery_delay_days":25,"is_late":1,"payment_type":"credit_card",
       "customer_state":"SP"}'
# -> {"low_review_probability": 0.78, "risk_flag": true, ...}

# 5. Semantic search over real reviews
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

- **Principled target formulation.** Olist comprises ~97% one-time buyers, making a classic
  repeat-purchase *churn* label degenerate (~98% positive). The primary
  supervised task is framed as **predicting low-satisfaction orders** (1–2★), which
  is genuinely imbalanced (~13%), business-critical, and learnable.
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

*Built by Devisri Bandaru*
