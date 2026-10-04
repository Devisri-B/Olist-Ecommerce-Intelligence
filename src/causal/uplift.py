"""Causal Machine Learning & Uplift Modeling Engine.

Implements:
1. Meta-Learners for Conditional Average Treatment Effect (CATE):
   - S-Learner (Single-model estimator with treatment indicator)
   - T-Learner (Two-model estimator: separate treatment and control models)
   - X-Learner (Künzel et al. 2019: cross-imputed counterfactuals with propensity weighting)
2. Four-Quadrant Customer Uplift Segmentation:
   - Persuadables (Target: high positive uplift tau > 0)
   - Sure Things (Do not discount: buy anyway, tau ~ 0)
   - Lost Causes (Do not spend: will not buy, tau ~ 0)
   - Sleeping Dogs (Do not contact: outreach triggers churn, tau < 0)
3. Causal Evaluation Metrics & Policy Optimization:
   - Qini curves & Qini coefficients
   - Cumulative Gain curves & AUUC (Area Under the Uplift Curve)
   - Decile uplift charts
   - Net Incremental Revenue & Optimal Cutoff optimizer
"""
from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from src import config
from src.utils import get_logger

log = get_logger("causal.uplift")


def get_default_base_learner(is_classification: bool = True) -> Any:
    """Return default LightGBM base learner."""
    if is_classification:
        return lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            random_state=config.RANDOM_STATE,
            verbose=-1,
        )
    return lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        random_state=config.RANDOM_STATE,
        verbose=-1,
    )


class SLearner:
    """S-Learner (Single Model Meta-Learner).

    Fits a single model mu(X, W) -> Y and estimates CATE as:
    tau_hat(X) = mu(X, 1) - mu(X, 0)
    """

    def __init__(self, base_estimator: Any | None = None, is_classification: bool = True):
        self.is_classification = is_classification
        self.base_estimator = base_estimator or get_default_base_learner(is_classification)
        self.model_: Any | None = None
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, treatment: np.ndarray, y: np.ndarray) -> SLearner:
        self.feature_names_ = list(X.columns)
        X_aug = X.copy()
        X_aug["_treatment_"] = treatment
        self.model_ = clone(self.base_estimator)
        self.model_.fit(X_aug, y)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("SLearner is not fitted.")
        X_treat = X[self.feature_names_].copy()
        X_ctrl = X[self.feature_names_].copy()
        X_treat["_treatment_"] = 1
        X_ctrl["_treatment_"] = 0

        if self.is_classification and hasattr(self.model_, "predict_proba"):
            pred_1 = self.model_.predict_proba(X_treat)[:, 1]
            pred_0 = self.model_.predict_proba(X_ctrl)[:, 1]
        else:
            pred_1 = self.model_.predict(X_treat)
            pred_0 = self.model_.predict(X_ctrl)

        return pred_1 - pred_0


class TLearner:
    """T-Learner (Two-Model Meta-Learner).

    Fits separate models mu_0(X) on control (W=0) and mu_1(X) on treated (W=1):
    tau_hat(X) = mu_1(X) - mu_0(X)
    """

    def __init__(self, base_estimator: Any | None = None, is_classification: bool = True):
        self.is_classification = is_classification
        self.base_estimator = base_estimator or get_default_base_learner(is_classification)
        self.model_0_: Any | None = None
        self.model_1_: Any | None = None
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, treatment: np.ndarray, y: np.ndarray) -> TLearner:
        self.feature_names_ = list(X.columns)
        idx_0 = treatment == 0
        idx_1 = treatment == 1

        self.model_0_ = clone(self.base_estimator)
        self.model_1_ = clone(self.base_estimator)

        self.model_0_.fit(X.loc[idx_0, self.feature_names_], y[idx_0])
        self.model_1_.fit(X.loc[idx_1, self.feature_names_], y[idx_1])
        return self

    def predict_counterfactuals(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model_0_ is None or self.model_1_ is None:
            raise ValueError("TLearner is not fitted.")
        feats = X[self.feature_names_]
        if self.is_classification and hasattr(self.model_0_, "predict_proba"):
            y0 = self.model_0_.predict_proba(feats)[:, 1]
            y1 = self.model_1_.predict_proba(feats)[:, 1]
        else:
            y0 = self.model_0_.predict(feats)
            y1 = self.model_1_.predict(feats)
        return y0, y1

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        y0, y1 = self.predict_counterfactuals(X)
        return y1 - y0


class XLearner:
    """X-Learner (Künzel et al. 2019 Meta-Learner).

    Superior performance when treatment and control sample sizes are imbalanced.
    Stage 1: Fit mu_0(X) on control, mu_1(X) on treated.
    Stage 2: Impute counterfactual treatment effects:
             D_1 = Y_1 - mu_0(X_1)
             D_0 = mu_1(X_0) - Y_0
    Stage 3: Fit tau_1(X) to predict D_1, and tau_0(X) to predict D_0.
    Stage 4: Propensity weighting:
             tau_hat(X) = e(X) * tau_0(X) + (1 - e(X)) * tau_1(X)
    """

    def __init__(
        self,
        base_estimator: Any | None = None,
        cate_estimator: Any | None = None,
        propensity_estimator: Any | None = None,
        is_classification: bool = True,
    ):
        self.is_classification = is_classification
        self.base_estimator = base_estimator or get_default_base_learner(is_classification)
        self.cate_estimator = cate_estimator or lgb.LGBMRegressor(
            n_estimators=100, learning_rate=0.05, num_leaves=31, random_state=config.RANDOM_STATE, verbose=-1
        )
        self.propensity_estimator = propensity_estimator or LogisticRegression(max_iter=500)

        self.mu_0_: Any | None = None
        self.mu_1_: Any | None = None
        self.tau_0_: Any | None = None
        self.tau_1_: Any | None = None
        self.propensity_model_: Any | None = None
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, treatment: np.ndarray, y: np.ndarray) -> XLearner:
        self.feature_names_ = list(X.columns)
        w = np.asarray(treatment)
        y = np.asarray(y, dtype=float)
        idx_0 = w == 0
        idx_1 = w == 1

        X_0 = X.loc[idx_0, self.feature_names_]
        X_1 = X.loc[idx_1, self.feature_names_]
        y_0 = y[idx_0]
        y_1 = y[idx_1]

        # Stage 1: Fit outcome response models
        self.mu_0_ = clone(self.base_estimator)
        self.mu_1_ = clone(self.base_estimator)
        self.mu_0_.fit(X_0, y_0)
        self.mu_1_.fit(X_1, y_1)

        # Stage 2: Impute counterfactual treatment effects
        if self.is_classification and hasattr(self.mu_0_, "predict_proba"):
            mu0_on_1 = self.mu_0_.predict_proba(X_1)[:, 1]
            mu1_on_0 = self.mu_1_.predict_proba(X_0)[:, 1]
        else:
            mu0_on_1 = self.mu_0_.predict(X_1)
            mu1_on_0 = self.mu_1_.predict(X_0)

        D_1 = y_1 - mu0_on_1
        D_0 = mu1_on_0 - y_0

        # Stage 3: Fit CATE models on imputed differences
        self.tau_1_ = clone(self.cate_estimator)
        self.tau_0_ = clone(self.cate_estimator)
        self.tau_1_.fit(X_1, D_1)
        self.tau_0_.fit(X_0, D_0)

        # Stage 4: Propensity score model e(X) = P(W=1|X)
        self.propensity_model_ = clone(self.propensity_estimator)
        self.propensity_model_.fit(X[self.feature_names_], w)

        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        if self.tau_0_ is None or self.tau_1_ is None or self.propensity_model_ is None:
            raise ValueError("XLearner is not fitted.")
        feats = X[self.feature_names_]

        pred_tau_0 = self.tau_0_.predict(feats)
        pred_tau_1 = self.tau_1_.predict(feats)

        if hasattr(self.propensity_model_, "predict_proba"):
            e_x = self.propensity_model_.predict_proba(feats)[:, 1]
        else:
            e_x = np.full(len(X), 0.5)

        # Convex combination
        cate = e_x * pred_tau_0 + (1.0 - e_x) * pred_tau_1
        return cate


class UpliftSegmenter:
    """Classifies customers into 4 classic business quadrants based on baseline & CATE."""

    @staticmethod
    def segment(
        predicted_cate: np.ndarray,
        baseline_intent: np.ndarray,
        uplift_threshold: float = 0.04,
        baseline_threshold: float = 0.12,
        sleeping_dog_threshold: float = -0.01,
    ) -> np.ndarray:
        n = len(predicted_cate)
        segments = np.empty(n, dtype=object)

        is_sleeping_dog = predicted_cate < sleeping_dog_threshold
        is_persuadable = (predicted_cate >= uplift_threshold) & (~is_sleeping_dog)
        is_sure_thing = (~is_persuadable) & (~is_sleeping_dog) & (baseline_intent >= baseline_threshold)
        is_lost_cause = (~is_persuadable) & (~is_sleeping_dog) & (~is_sure_thing)

        segments[is_persuadable] = "Persuadables"
        segments[is_sure_thing] = "Sure Things"
        segments[is_lost_cause] = "Lost Causes"
        segments[is_sleeping_dog] = "Sleeping Dogs"
        return segments


class UpliftEvaluator:
    """Comprehensive Causal Uplift Evaluator: Qini, AUUC, Decile Lifts, ROI Optimization."""

    @staticmethod
    def compute_qini_curve(
        y_true: np.ndarray,
        treatment: np.ndarray,
        predicted_cate: np.ndarray,
        n_bins: int = 50,
    ) -> dict[str, Any]:
        """Compute Qini curve and Qini coefficient.

        Qini(t) = n_{t,1} - n_{t,0} * (N_{t,1} / N_{t,0})
        """
        df = pd.DataFrame({
            "y": np.asarray(y_true, dtype=float),
            "w": np.asarray(treatment, dtype=int),
            "cate": np.asarray(predicted_cate, dtype=float),
        }).sort_values("cate", ascending=False).reset_index(drop=True)

        n_total = len(df)
        total_w1 = (df["w"] == 1).sum()
        total_w0 = (df["w"] == 0).sum()
        ratio = total_w1 / max(total_w0, 1)

        # Cumulative counts
        df["cum_n1"] = (df["w"] == 1).cumsum()
        df["cum_n0"] = (df["w"] == 0).cumsum()
        df["cum_y1"] = ((df["w"] == 1) * df["y"]).cumsum()
        df["cum_y0"] = ((df["w"] == 0) * df["y"]).cumsum()

        # Qini formula: cum_y1 - cum_y0 * (cum_n1 / cum_n0) or global scaling cum_y1 - cum_y0 * ratio
        df["qini"] = df["cum_y1"] - df["cum_y0"] * ratio
        df["random_qini"] = (np.arange(1, n_total + 1) / n_total) * (df["cum_y1"].iloc[-1] - df["cum_y0"].iloc[-1] * ratio)

        step = max(1, n_total // n_bins)
        sampled = df.iloc[::step].copy()
        if sampled.index[-1] != df.index[-1]:
            sampled = pd.concat([sampled, df.iloc[[-1]]])

        # Compute Qini Score (Area between model Qini and Random Qini)
        x_norm = np.arange(1, n_total + 1) / n_total
        qini_area = np.trapezoid(df["qini"].to_numpy(), x_norm)
        random_area = np.trapezoid(df["random_qini"].to_numpy(), x_norm)
        qini_score = float(qini_area - random_area)

        # AUUC (Area Under the Uplift Curve / Cumulative Gain)
        # Gain(t) = (cum_y1 / cum_n1) - (cum_y0 / cum_n0)
        cum_n1_safe = np.maximum(df["cum_n1"].to_numpy(), 1)
        cum_n0_safe = np.maximum(df["cum_n0"].to_numpy(), 1)
        cum_gain = (df["cum_y1"].to_numpy() / cum_n1_safe) - (df["cum_y0"].to_numpy() / cum_n0_safe)
        auuc_score = float(np.trapezoid(cum_gain, x_norm))

        curve_points = []
        for _, row in sampled.iterrows():
            frac = float(row.name + 1) / n_total
            curve_points.append({
                "targeted_fraction": round(frac, 3),
                "qini_value": round(float(row["qini"]), 2),
                "random_qini_value": round(float(row["random_qini"]), 2),
            })

        return {
            "qini_score": round(qini_score, 2),
            "auuc_score": round(auuc_score, 4),
            "curve_points": curve_points,
            "total_treatment_conversions": int(df["cum_y1"].iloc[-1]),
            "total_control_conversions": int(df["cum_y0"].iloc[-1]),
        }

    @staticmethod
    def compute_decile_table(
        y_true: np.ndarray,
        treatment: np.ndarray,
        predicted_cate: np.ndarray,
        n_deciles: int = 10,
    ) -> list[dict[str, Any]]:
        """Compute uplift performance breakdown across 10 deciles of predicted CATE."""
        df = pd.DataFrame({
            "y": np.asarray(y_true, dtype=float),
            "w": np.asarray(treatment, dtype=int),
            "cate": np.asarray(predicted_cate, dtype=float),
        })

        # Bin into deciles (decile 1 = highest predicted uplift)
        df["decile"] = pd.qcut(df["cate"].rank(method="first", ascending=False), q=n_deciles, labels=False) + 1

        deciles = []
        cum_treated_conv = 0
        cum_control_conv = 0

        for d in range(1, n_deciles + 1):
            sub = df[df["decile"] == d]
            treat_sub = sub[sub["w"] == 1]
            ctrl_sub = sub[sub["w"] == 0]

            n_t = len(treat_sub)
            n_c = len(ctrl_sub)
            y_t = treat_sub["y"].sum()
            y_c = ctrl_sub["y"].sum()

            p_t = y_t / max(n_t, 1)
            p_c = y_c / max(n_c, 1)
            uplift = p_t - p_c

            cum_treated_conv += y_t
            cum_control_conv += y_c

            deciles.append({
                "decile": d,
                "n_customers": len(sub),
                "mean_predicted_cate": round(float(sub["cate"].mean()), 4),
                "treatment_conv_rate": round(float(p_t), 4),
                "control_conv_rate": round(float(p_c), 4),
                "observed_uplift": round(float(uplift), 4),
                "incremental_conversions": round(float(n_t * uplift), 1),
            })

        return deciles

    @staticmethod
    def simulate_roi_policy(
        predicted_cate: np.ndarray,
        baseline_prob: np.ndarray,
        avg_order_value: np.ndarray,
        margin_pct: float = 0.35,
        discount_pct: float = 0.15,
        send_cost: float = 1.20,
    ) -> dict[str, Any]:
        """Simulate marketing ROI under CATE-optimal targeting vs naive heuristics.

        Compares:
        1. Optimal CATE Targeting: target user i iff CATE_i * Margin > Cost_i
        2. Target All (Naive Campaign)
        3. High-Propensity / High-Probability Targeting (Supervised ML blunder: discounts users who buy anyway)
        """
        cate = np.asarray(predicted_cate, dtype=float)
        p0 = np.asarray(baseline_prob, dtype=float)
        aov = np.asarray(avg_order_value, dtype=float)

        margin_per_order = aov * margin_pct
        cost_per_treatment = (discount_pct * aov * (p0 + np.maximum(cate, 0))) + send_cost

        # Net expected profit from treating user i: E[Lift] * Margin - Cost
        expected_incremental_margin = cate * margin_per_order
        net_treatment_value = expected_incremental_margin - cost_per_treatment

        # 1. Optimal CATE Policy: target only where net_treatment_value > 0
        target_optimal = net_treatment_value > 0

        # 2. Target All Policy
        target_all = np.ones(len(cate), dtype=bool)

        # 3. Naive High-Probability Supervised Policy (target top 30% most likely to buy)
        cutoff_prob = np.percentile(p0, 70)
        target_naive_high_intent = p0 >= cutoff_prob

        # Calculate metrics for each strategy
        def _calc_stats(mask: np.ndarray) -> dict[str, float]:
            n_targeted = int(mask.sum())
            total_spend = float(cost_per_treatment[mask].sum()) if n_targeted > 0 else 0.0
            inc_margin = float(expected_incremental_margin[mask].sum()) if n_targeted > 0 else 0.0
            net_profit = inc_margin - total_spend
            roi = (net_profit / total_spend) * 100 if total_spend > 0 else 0.0
            return {
                "targeted_count": n_targeted,
                "targeted_pct": round(n_targeted / len(cate) * 100, 1),
                "campaign_spend_brl": round(total_spend, 2),
                "incremental_gross_margin_brl": round(inc_margin, 2),
                "net_profit_brl": round(net_profit, 2),
                "roi_pct": round(roi, 1),
            }

        return {
            "optimal_causal_policy": _calc_stats(target_optimal),
            "target_all_policy": _calc_stats(target_all),
            "target_high_intent_supervised_policy": _calc_stats(target_naive_high_intent),
            "profit_uplift_vs_target_all": round(
                _calc_stats(target_optimal)["net_profit_brl"] - _calc_stats(target_all)["net_profit_brl"], 2
            ),
            "profit_uplift_vs_supervised_ml": round(
                _calc_stats(target_optimal)["net_profit_brl"]
                - _calc_stats(target_naive_high_intent)["net_profit_brl"],
                2,
            ),
        }
