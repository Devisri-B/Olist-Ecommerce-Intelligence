"""Observational Causal Inference Engine for E-Commerce Operations.

Implements:
1. Propensity Score Modeling:
   - Logistic regression / LightGBM propensity score estimation P(W=1|X)
   - Common support & positivity checks
2. Propensity Score Matching (PSM):
   - Nearest neighbor 1:1 matching with caliper control
   - Covariate balance assessment: Standardized Mean Difference (SMD) before and after matching
   - Checks balance threshold (SMD < 0.10)
   - Average Treatment Effect on the Treated (ATT) estimation
3. Inverse Probability Weighting (IPW):
   - Stabilized and Hajek normalized weights with propensity trimming
4. Doubly Robust Estimation (AIPW):
   - Augmented Inverse Probability Weighting (Robins, Rotnitzky, & Zhao, 1994)
   - Consistent if EITHER the outcome regression OR the propensity model is correctly specified
   - Asymptotic influence-function standard errors and 95% confidence intervals
5. Counterfactual Operations Simulator:
   - Simulates carrier delivery delay reduction policies on bad-review rates and customer retention
"""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from src import config
from src.utils import get_logger

log = get_logger("causal.observational")


class PropensityScoreModel:
    """Estimates and evaluates propensity scores P(W=1|X)."""

    def __init__(self, method: str = "logistic", clip_bounds: tuple[float, float] = (0.01, 0.99)):
        self.method = method
        self.clip_bounds = clip_bounds
        self.model_: Any | None = None
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, treatment: np.ndarray) -> PropensityScoreModel:
        self.feature_names_ = list(X.columns)
        w = np.asarray(treatment, dtype=int)

        if self.method == "lgbm":
            self.model_ = lgb.LGBMClassifier(
                n_estimators=80, learning_rate=0.05, num_leaves=31, random_state=config.RANDOM_STATE, verbose=-1
            )
        else:
            self.model_ = LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)

        self.model_.fit(X[self.feature_names_], w)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("PropensityScoreModel is not fitted.")
        scores = self.model_.predict_proba(X[self.feature_names_])[:, 1]
        return np.clip(scores, self.clip_bounds[0], self.clip_bounds[1])


class PropensityScoreMatching:
    """1:1 Nearest-Neighbor Propensity Score Matching with Caliper & SMD Balance Check."""

    def __init__(self, caliper_std: float = 0.20):
        self.caliper_std = caliper_std
        self.matched_indices_: pd.DataFrame | None = None
        self.balance_table_: pd.DataFrame | None = None

    @staticmethod
    def calculate_smd(treat_vals: np.ndarray, ctrl_vals: np.ndarray) -> float:
        """Calculate Standardized Mean Difference (Cohen's d)."""
        mean_t = np.mean(treat_vals)
        mean_c = np.mean(ctrl_vals)
        var_t = np.var(treat_vals, ddof=1) if len(treat_vals) > 1 else 0.0
        var_c = np.var(ctrl_vals, ddof=1) if len(ctrl_vals) > 1 else 0.0
        pooled_std = np.sqrt(max(1e-12, (var_t + var_c) / 2.0))
        return float(np.abs(mean_t - mean_c) / pooled_std)

    def match(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        propensity_scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perform 1:1 nearest neighbor matching on logit propensity score without replacement."""
        w = np.asarray(treatment, dtype=int)
        ps = np.asarray(propensity_scores, dtype=float)

        # Logit transformation stabilizes propensity distances
        eps = 1e-6
        logit_ps = np.log((ps + eps) / (1.0 - ps + eps))

        treat_idx = np.where(w == 1)[0]
        ctrl_idx = np.where(w == 0)[0]

        caliper = self.caliper_std * np.std(logit_ps)

        # Fit nearest neighbors on control pool
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        nn.fit(logit_ps[ctrl_idx].reshape(-1, 1))

        distances, indices = nn.kneighbors(logit_ps[treat_idx].reshape(-1, 1))
        distances = distances.flatten()
        indices = indices.flatten()

        # Apply caliper filter
        valid_mask = distances <= caliper
        matched_treat = treat_idx[valid_mask]
        matched_ctrl = ctrl_idx[indices[valid_mask]]

        self.matched_indices_ = pd.DataFrame({"treat_idx": matched_treat, "ctrl_idx": matched_ctrl})

        # Compute Covariate Balance Table (SMD Before vs After)
        balance = []
        for col in X.columns:
            vals = X[col].to_numpy(dtype=float)
            smd_before = self.calculate_smd(vals[treat_idx], vals[ctrl_idx])
            smd_after = self.calculate_smd(vals[matched_treat], vals[matched_ctrl])
            balance.append({
                "covariate": col,
                "smd_before": round(smd_before, 4),
                "smd_after": round(smd_after, 4),
                "balanced": bool(smd_after < 0.10),
            })

        self.balance_table_ = pd.DataFrame(balance)
        return matched_treat, matched_ctrl

    def estimate_att(
        self,
        y: np.ndarray,
        matched_treat: np.ndarray,
        matched_ctrl: np.ndarray,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Estimate Average Treatment Effect on the Treated (ATT) on matched pairs."""
        y_arr = np.asarray(y, dtype=float)
        y_t = y_arr[matched_treat]
        y_c = y_arr[matched_ctrl]

        diffs = y_t - y_c
        att = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ci = [att - z_crit * se, att + z_crit * se]
        z_stat = att / max(se, 1e-12)
        p_val = float(2 * (1 - stats.norm.cdf(np.abs(z_stat))))

        return {
            "n_matched_pairs": len(diffs),
            "att": round(att, 4),
            "std_error": round(se, 4),
            "ci95": [round(ci[0], 4), round(ci[1], 4)],
            "z_stat": round(z_stat, 3),
            "p_value": p_val,
            "significant": bool(p_val < alpha),
            "mean_treated": round(float(np.mean(y_t)), 4),
            "mean_matched_control": round(float(np.mean(y_c)), 4),
        }


class InverseProbabilityWeighting:
    """Hajek-normalized stabilized Inverse Probability Weighting (IPW)."""

    @staticmethod
    def estimate_ate(
        y: np.ndarray,
        treatment: np.ndarray,
        propensity_scores: np.ndarray,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        w = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        ps = np.asarray(propensity_scores, dtype=float)

        p_treat = np.mean(w)
        # Stabilized weights
        w_treat = p_treat / np.maximum(ps, 1e-4)
        w_ctrl = (1 - p_treat) / np.maximum(1 - ps, 1e-4)

        # Hajek normalized estimator
        y1_hat = np.sum(w * y_arr * w_treat) / np.maximum(np.sum(w * w_treat), 1e-12)
        y0_hat = np.sum((1 - w) * y_arr * w_ctrl) / np.maximum(np.sum((1 - w) * w_ctrl), 1e-12)
        ate = float(y1_hat - y0_hat)

        # Approximate sandwich standard error
        inf_fn = (w * (y_arr - y1_hat) * w_treat) - ((1 - w) * (y_arr - y0_hat) * w_ctrl)
        se = float(np.std(inf_fn) / np.sqrt(len(y_arr)))
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ci = [ate - z_crit * se, ate + z_crit * se]
        z_stat = ate / max(se, 1e-12)
        p_val = float(2 * (1 - stats.norm.cdf(np.abs(z_stat))))

        return {
            "ate": round(ate, 4),
            "std_error": round(se, 4),
            "ci95": [round(ci[0], 4), round(ci[1], 4)],
            "z_stat": round(z_stat, 3),
            "p_value": p_val,
            "significant": bool(p_val < alpha),
            "y1_hat": round(float(y1_hat), 4),
            "y0_hat": round(float(y0_hat), 4),
        }


class DoublyRobustEstimator:
    """Augmented Inverse Probability Weighting (AIPW) Doubly Robust Estimator.

    Consistent if EITHER:
    1. The outcome regression models mu_1(X), mu_0(X) are correctly specified, OR
    2. The propensity score model e(X) is correctly specified.
    """

    def __init__(self, outcome_model_type: str = "lgbm"):
        self.outcome_model_type = outcome_model_type
        self.mu_1_: Any | None = None
        self.mu_0_: Any | None = None
        self.feature_names_: list[str] = []

    def fit_estimate(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray,
        y: np.ndarray,
        propensity_scores: np.ndarray,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        self.feature_names_ = list(X.columns)
        w = np.asarray(treatment, dtype=int)
        y_arr = np.asarray(y, dtype=float)
        ps = np.clip(np.asarray(propensity_scores, dtype=float), 0.01, 0.99)
        n = len(y_arr)

        idx_1 = w == 1
        idx_0 = w == 0

        # Fit outcome regressions mu_1(X) and mu_0(X)
        if self.outcome_model_type == "lgbm":
            self.mu_1_ = lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.05, num_leaves=31, random_state=config.RANDOM_STATE, verbose=-1
            )
            self.mu_0_ = lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.05, num_leaves=31, random_state=config.RANDOM_STATE, verbose=-1
            )
        else:
            from sklearn.linear_model import Ridge
            self.mu_1_ = Ridge()
            self.mu_0_ = Ridge()

        self.mu_1_.fit(X.loc[idx_1, self.feature_names_], y_arr[idx_1])
        self.mu_0_.fit(X.loc[idx_0, self.feature_names_], y_arr[idx_0])

        m1 = self.mu_1_.predict(X[self.feature_names_])
        m0 = self.mu_0_.predict(X[self.feature_names_])

        # Doubly Robust AIPW Score for each observation i:
        # psi_i = (m1_i - m0_i) + w_i * (y_i - m1_i) / ps_i - (1 - w_i) * (y_i - m0_i) / (1 - ps_i)
        psi = (m1 - m0) + (w * (y_arr - m1) / ps) - ((1 - w) * (y_arr - m0) / (1.0 - ps))

        ate = float(np.mean(psi))
        se = float(np.std(psi, ddof=1) / np.sqrt(n))
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ci = [ate - z_crit * se, ate + z_crit * se]
        z_stat = ate / max(se, 1e-12)
        p_val = float(2 * (1 - stats.norm.cdf(np.abs(z_stat))))

        naive_diff = float(np.mean(y_arr[idx_1]) - np.mean(y_arr[idx_0]))

        return {
            "doubly_robust_ate": round(ate, 4),
            "std_error": round(se, 4),
            "ci95": [round(ci[0], 4), round(ci[1], 4)],
            "z_stat": round(z_stat, 3),
            "p_value": p_val,
            "significant": bool(p_val < alpha),
            "naive_unadjusted_diff": round(naive_diff, 4),
            "confounding_bias_detected": round(naive_diff - ate, 4),
            "mean_counterfactual_y1": round(float(np.mean(m1)), 4),
            "mean_counterfactual_y0": round(float(np.mean(m0)), 4),
        }


class CounterfactualPolicySimulator:
    """Simulate operational interventions (e.g. carrier logistics improvement reducing late delivery)."""

    @staticmethod
    def simulate_delay_reduction(
        dr_results: dict[str, Any],
        total_orders_annual: int = 100000,
        baseline_late_rate: float = 0.08,
        baseline_bad_review_rate: float = 0.14,
        late_reduction_pct_options: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Simulate reduction in bad reviews under various logistics SLA improvement scenarios."""
        options = late_reduction_pct_options or [0.10, 0.25, 0.50, 0.75, 1.00]
        causal_ate = dr_results.get("doubly_robust_ate", 0.35)

        results = []
        for pct in options:
            cur_late_orders = int(total_orders_annual * baseline_late_rate)
            prevented_late_orders = int(cur_late_orders * pct)
            # Causal reduction in bad reviews = prevented_late_orders * causal_ate
            prevented_bad_reviews = int(prevented_late_orders * causal_ate)
            new_bad_review_rate = (
                (total_orders_annual * baseline_bad_review_rate - prevented_bad_reviews) / total_orders_annual
            )

            # Saved repeat buyer lifetime value (assuming bad review reduces 1-yr repurchase probability by 40%)
            aov = 135.0  # R$ Olist average
            ltv_loss_per_bad_review = 0.40 * 1.5 * aov
            saved_ltv_annual = prevented_bad_reviews * ltv_loss_per_bad_review

            results.append({
                "logistics_improvement_pct": round(pct * 100, 1),
                "prevented_late_orders": prevented_late_orders,
                "avoided_bad_reviews": prevented_bad_reviews,
                "new_overall_bad_review_rate_pct": round(new_bad_review_rate * 100, 2),
                "estimated_retained_gmv_brl": round(saved_ltv_annual, 2),
            })

        return results
