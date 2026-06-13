"""Experimentation / causal-inference layer (Data-Scientist angle).

Olist is observational, so instead of pretending we ran an RCT we demonstrate the
full experimentation toolkit an e-commerce DS is expected to own:

1. **Hypothesis test** — do late deliveries cause more low-review orders?
   Two-proportion z-test with effect size (Cohen's h) and a 95% CI on the
   difference in bad-review rates.
2. **Power / sample-size** — given the observed baseline and a target minimum
   detectable effect, how many orders per arm would a real A/B test need?
3. **Confound control** — because late orders differ (freight, distance), we also
   fit a logistic regression of low_review ~ is_late + controls and report the
   adjusted odds ratio, showing the association survives basic adjustment.

Usage:
    python -m src.experiments.ab_test
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_effectsize,
    test_proportions_2indep,
)

from src import config
from src.utils import get_logger

warnings.filterwarnings("ignore")
log = get_logger("experiments.ab_test")


def two_proportion_test(df: pd.DataFrame) -> dict:
    a = df[df["is_late"] == 0]["low_review"]      # control: on-time
    b = df[df["is_late"] == 1]["low_review"]      # treatment: late
    p_a, p_b = a.mean(), b.mean()
    n_a, n_b = len(a), len(b)

    stat, pval = test_proportions_2indep(
        b.sum(), n_b, a.sum(), n_a, method="wald", compare="diff")
    lo, hi = confint_proportions_2indep(b.sum(), n_b, a.sum(), n_a, compare="diff")
    h = proportion_effectsize(p_b, p_a)  # Cohen's h

    return {
        "control_on_time": {"n": int(n_a), "bad_review_rate": round(float(p_a), 4)},
        "treatment_late": {"n": int(n_b), "bad_review_rate": round(float(p_b), 4)},
        "abs_difference": round(float(p_b - p_a), 4),
        "relative_lift_pct": round(float((p_b - p_a) / p_a * 100), 1),
        "ci95_difference": [round(float(lo), 4), round(float(hi), 4)],
        "z_stat": round(float(stat), 2),
        "p_value": float(pval),
        "cohens_h": round(float(h), 3),
        "significant_at_0.05": bool(pval < 0.05),
    }


def power_analysis(baseline: float, mde_rel: float = 0.10,
                   alpha: float = 0.05, power: float = 0.8) -> dict:
    """Sample size per arm to detect a `mde_rel` relative change in `baseline`."""
    p1 = baseline
    p2 = baseline * (1 + mde_rel)
    effect = proportion_effectsize(p2, p1)
    n = NormalIndPower().solve_power(effect_size=effect, alpha=alpha,
                                     power=power, alternative="two-sided")
    return {
        "baseline_rate": round(baseline, 4),
        "min_detectable_effect_rel": mde_rel,
        "alpha": alpha, "power": power,
        "required_n_per_arm": int(np.ceil(n)),
    }


def adjusted_odds_ratio(df: pd.DataFrame) -> dict:
    import statsmodels.formula.api as smf
    d = df.copy()
    d["log_order_value"] = np.log1p(d["order_value"])
    d["log_freight"] = np.log1p(d["freight_value"])
    model = smf.logit(
        "low_review ~ is_late + log_order_value + log_freight + n_items + max_installments",
        data=d).fit(disp=0)
    or_late = float(np.exp(model.params["is_late"]))
    ci = model.conf_int().loc["is_late"].apply(lambda x: float(np.exp(x)))
    return {
        "adjusted_odds_ratio_is_late": round(or_late, 2),
        "ci95": [round(float(ci[0]), 2), round(float(ci[1]), 2)],
        "pseudo_r2": round(float(model.prsquared), 4),
    }


def run() -> dict:
    df = pd.read_parquet(config.PROCESSED_DIR / "order_model.parquet")
    df = df.dropna(subset=["is_late", "low_review", "order_value", "freight_value"])
    df["is_late"] = df["is_late"].astype(int)

    test = two_proportion_test(df)
    power = power_analysis(baseline=test["control_on_time"]["bad_review_rate"])
    adj = adjusted_odds_ratio(df)

    result = {"hypothesis_test": test, "power_analysis": power, "adjusted_model": adj}
    (config.REPORTS_DIR / "ab_test.json").write_text(json.dumps(result, indent=2, default=str))

    log.info("Late vs on-time bad-review rate: %.1f%% vs %.1f%% (p=%.2e, +%.0f%% relative)",
             100 * test["treatment_late"]["bad_review_rate"],
             100 * test["control_on_time"]["bad_review_rate"],
             test["p_value"], test["relative_lift_pct"])
    log.info("Adjusted odds ratio (late): %.2f [%.2f, %.2f] | A/B needs ~%d orders/arm",
             adj["adjusted_odds_ratio_is_late"], adj["ci95"][0], adj["ci95"][1],
             power["required_n_per_arm"])
    return result


if __name__ == "__main__":
    run()
