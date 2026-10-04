"""Grounded simulation of a marketing discount campaign on real Olist customers.

Builds a reproducible, high-signal dataset anchoring on the 93,358 real Olist customers
in `data/processed/customer_features.parquet`.

Generates:
1. Realistic heterogeneous treatment effects (CATE):
   - Persuadables: moderate recency, price-sensitive repeat buyers (+12-25% uplift)
   - Sure Things: high-monetary loyalists (high baseline conversion, near 0% uplift)
   - Lost Causes: dormant 500+ day recency users (near 0% conversion regardless)
   - Sleeping Dogs: delivery-fatigued users with high late-rate (-5% uplift / unsubscribe)
2. Realistic marketing campaign assignment with both observational confounding & RCT holdout:
   - Propensity score P(W=1|X)
   - Realized conversion outcome Y
   - True counterfactuals (Y0, Y1, true_cate) for mathematical validation
   - Unit economics (coupon discount cost, order margin, net profit)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src import config
from src.utils import get_logger

log = get_logger("causal.campaign_simulation")


def generate_campaign_data(
    customer_df: pd.DataFrame | None = None,
    random_seed: int = config.RANDOM_STATE,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Generate realistic marketing uplift dataset from real Olist customer profiles."""
    rng = np.random.default_rng(random_seed)

    if customer_df is None:
        p = config.PROCESSED_DIR / "customer_features.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run data pipeline first.")
        customer_df = pd.read_parquet(p)

    df = customer_df.copy()
    n = len(df)
    log.info("Simulating promotional discount campaign for %d Olist customers ...", n)

    # Standardize / log-transform key driver features
    log_monetary = np.log1p(df["monetary"].fillna(50).clip(lower=0).to_numpy())
    log_freq = np.log1p(df["frequency"].fillna(1).clip(lower=1).to_numpy())
    recency = df["recency_days"].fillna(200).clip(0, 700).to_numpy()
    delivery_days = df["avg_delivery_days"].fillna(12).clip(1, 60).to_numpy()
    late_rate = df["late_rate"].fillna(0).clip(0, 1).to_numpy()
    aov = df["avg_order_value"].fillna(100).clip(20, 1000).to_numpy()
    is_repeat = df["is_repeat_buyer"].fillna(0).astype(int).to_numpy()

    # 1. Baseline propensity to convert WITHOUT promotion (Y0 logit)
    # Higher for recent buyers, repeat buyers, lower for long delivery history
    z0 = (
        -2.4
        - 0.0035 * (recency - 200)
        + 0.55 * log_freq
        + 0.20 * (log_monetary - 4.5)
        - 0.025 * (delivery_days - 12)
        - 0.60 * late_rate
        + 0.35 * is_repeat
    )
    p0 = expit(z0)

    # 2. Heterogeneous Treatment Effect (True CATE tau)
    # Persuadables: moderate recency (60-250 days), price-sensitive, repeat buyers
    recency_sweet_spot = np.exp(-((recency - 120) ** 2) / (2 * (80 ** 2)))
    persuadable_boost = 0.16 * recency_sweet_spot * (1.0 + 0.3 * is_repeat)

    # Sure Things: very recent + high frequency -> high p0, low incremental uplift
    sure_thing_dampener = -0.08 * (p0 > 0.25).astype(float)

    # Lost Causes: very dormant (recency > 400) -> uplift drops to near zero
    lost_cause_dampener = np.where(recency > 400, -0.10 * (recency - 400) / 300, 0.0)

    # Sleeping Dogs: high delivery fatigue (late_rate > 0.25) -> spamming them causes negative uplift
    sleeping_dog_penalty = np.where(late_rate > 0.20, -0.06 * (late_rate / 0.5), 0.0)

    # Combined true CATE
    true_cate = persuadable_boost + sure_thing_dampener + lost_cause_dampener + sleeping_dog_penalty
    # Ensure probabilities remain bounded in [0, 1]
    p1 = np.clip(p0 + true_cate, 0.001, 0.999)
    true_cate_clipped = p1 - p0

    # 3. Treatment Assignment Mechanism P(W=1|X)
    # Realistic marketing policy with confounding: marketing team prioritizes high-value / repeat users
    z_assign = (
        -0.2
        + 0.35 * log_freq
        + 0.25 * (log_monetary - 4.5)
        - 0.002 * (recency - 200)
        + rng.normal(0, 0.5, size=n)
    )
    propensity = expit(z_assign)
    propensity = np.clip(propensity, 0.10, 0.90)  # satisfy positivity assumption

    # Half the dataset is a clean 50/50 RCT holdout, half is observational targeted marketing
    is_rct = rng.binomial(1, 0.5, size=n).astype(bool)
    treatment_prob = np.where(is_rct, 0.5, propensity)
    treatment = rng.binomial(1, treatment_prob, size=n)

    # 4. Realized Outcomes
    y0_realized = rng.binomial(1, p0)
    y1_realized = rng.binomial(1, p1)
    outcome = np.where(treatment == 1, y1_realized, y0_realized)

    # 5. True Business Quadrants
    # Persuadable: tau >= 0.05
    # Sure Thing: tau < 0.05 and p0 >= 0.15
    # Lost Cause: tau < 0.05 and p0 < 0.15 and tau >= -0.01
    # Sleeping Dog: tau < -0.01
    quadrant = np.empty(n, dtype=object)
    quadrant[true_cate_clipped >= 0.05] = "Persuadables"
    quadrant[(true_cate_clipped < 0.05) & (p0 >= 0.12)] = "Sure Things"
    quadrant[(true_cate_clipped < 0.05) & (p0 < 0.12) & (true_cate_clipped >= -0.01)] = "Lost Causes"
    quadrant[true_cate_clipped < -0.01] = "Sleeping Dogs"

    # 6. Unit Economics & ROI Simulation
    # Coupon: 15% discount off next order + R$1.20 SMS/dispatch fee
    gross_margin_rate = 0.35  # 35% marketplace take + product gross margin
    coupon_discount_value = 0.15 * aov
    send_cost = 1.20

    revenue = outcome * aov
    gross_profit = outcome * (aov * gross_margin_rate)
    campaign_cost = treatment * (outcome * coupon_discount_value + send_cost)
    net_profit = gross_profit - campaign_cost

    sim_df = pd.DataFrame({
        "customer_unique_id": df["customer_unique_id"],
        "recency_days": recency,
        "frequency": df["frequency"].fillna(1).astype(int),
        "monetary": df["monetary"].fillna(50).round(2),
        "avg_order_value": aov.round(2),
        "avg_delivery_days": delivery_days.round(1),
        "late_rate": late_rate.round(3),
        "avg_installments": df["avg_installments"].fillna(1).round(1),
        "tenure_days": df["tenure_days"].fillna(100).astype(int),
        "is_repeat_buyer": is_repeat,
        "is_rct": is_rct.astype(int),
        "propensity_score": propensity.round(4),
        "treatment": treatment,
        "conversion": outcome,
        "p0_baseline": p0.round(4),
        "p1_treated": p1.round(4),
        "true_cate": true_cate_clipped.round(4),
        "true_quadrant": quadrant,
        "simulated_revenue": revenue.round(2),
        "campaign_cost": campaign_cost.round(2),
        "net_profit": net_profit.round(2),
    })

    if save_path is None:
        save_path = config.PROCESSED_DIR / "campaign_uplift.parquet"

    save_path.parent.mkdir(parents=True, exist_ok=True)
    sim_df.to_parquet(save_path, index=False)
    log.info(
        "Saved campaign simulation to %s (%d rows | Conversion: %.2f%% | Treated: %.1f%%)",
        save_path,
        n,
        100 * outcome.mean(),
        100 * treatment.mean(),
    )
    return sim_df


if __name__ == "__main__":
    generate_campaign_data()
