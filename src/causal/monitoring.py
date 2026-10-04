"""Model Interpretability & Production Drift Monitoring.

Implements:
1. Automated Data Drift Detection:
   - Population Stability Index (PSI) with standard credit/risk and ML thresholds:
     * PSI < 0.10: Stable / Green (no action needed)
     * 0.10 <= PSI <= 0.25: Moderate Shift / Amber (monitor closely)
     * PSI > 0.25: Significant Drift / Red (trigger model retraining alert)
   - Wasserstein Distance (Earth Mover's Distance) for continuous distributions
   - Traffic light system for production data monitoring
2. Model Explainability & SHAP:
   - TreeSHAP for global feature importance on CATE heterogeneity
   - Local waterfall breakdown for individual customer decision drivers
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.utils import get_logger

log = get_logger("causal.monitoring")


def compute_psi(
    reference: np.ndarray,
    target: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Calculate Population Stability Index (PSI) between reference and target distributions."""
    ref = np.asarray(reference, dtype=float)
    tar = np.asarray(target, dtype=float)
    ref = ref[~np.isnan(ref)]
    tar = tar[~np.isnan(tar)]

    if len(ref) == 0 or len(tar) == 0:
        return 0.0

    # Quantile bin edges from reference distribution
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(ref, percentiles)
    bin_edges[0] -= 1e-6
    bin_edges[-1] += 1e-6
    bin_edges = np.unique(bin_edges)

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    tar_counts, _ = np.histogram(tar, bins=bin_edges)

    p_ref = (ref_counts / len(ref)) + epsilon
    p_tar = (tar_counts / len(tar)) + epsilon

    # Normalize after epsilon
    p_ref /= np.sum(p_ref)
    p_tar /= np.sum(p_tar)

    psi = np.sum((p_tar - p_ref) * np.log(p_tar / p_ref))
    return float(np.maximum(0.0, psi))


def compute_wasserstein(reference: np.ndarray, target: np.ndarray) -> float:
    """Calculate 1-Wasserstein Distance (Earth Mover's Distance)."""
    ref = np.asarray(reference, dtype=float)
    tar = np.asarray(target, dtype=float)
    ref = ref[~np.isnan(ref)]
    tar = tar[~np.isnan(tar)]
    if len(ref) == 0 or len(tar) == 0:
        return 0.0
    return float(stats.wasserstein_distance(ref, tar))


class DataDriftMonitor:
    """Production data drift monitoring engine."""

    def __init__(
        self,
        green_threshold: float = 0.10,
        amber_threshold: float = 0.25,
    ):
        self.green_threshold = green_threshold
        self.amber_threshold = amber_threshold

    def evaluate_drift(
        self,
        reference_df: pd.DataFrame,
        target_df: pd.DataFrame,
        features: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute PSI and Wasserstein drift metrics across all features."""
        cols = features or [c for c in reference_df.columns if c in target_df.columns and c not in ["customer_unique_id", "order_id"]]

        results = []
        max_psi = 0.0
        n_red = 0
        n_amber = 0
        n_green = 0

        for col in cols:
            if not pd.api.types.is_numeric_dtype(reference_df[col]):
                continue
            ref_vals = reference_df[col].to_numpy(dtype=float)
            tar_vals = target_df[col].to_numpy(dtype=float)

            psi_val = compute_psi(ref_vals, tar_vals)
            w_dist = compute_wasserstein(ref_vals, tar_vals)

            if psi_val < self.green_threshold:
                status = "GREEN"
                action = "None (Distribution stable)"
                n_green += 1
            elif psi_val <= self.amber_threshold:
                status = "AMBER"
                action = "Investigate (Moderate shift detected)"
                n_amber += 1
            else:
                status = "RED"
                action = "Alert (Significant drift - trigger retraining)"
                n_red += 1

            max_psi = max(max_psi, psi_val)
            results.append({
                "feature": col,
                "psi": round(psi_val, 4),
                "wasserstein_distance": round(w_dist, 4),
                "status": status,
                "recommended_action": action,
            })

        overall_status = "RED" if n_red > 0 else ("AMBER" if n_amber > 0 else "GREEN")

        return {
            "overall_status": overall_status,
            "max_psi": round(max_psi, 4),
            "summary_counts": {"green": n_green, "amber": n_amber, "red": n_red, "total": len(results)},
            "feature_metrics": sorted(results, key=lambda x: x["psi"], reverse=True),
        }


class ExplainabilityEngine:
    """SHAP-based explainability for CATE and outcome models."""

    @staticmethod
    def explain_tree_model(
        model: Any,
        X_sample: pd.DataFrame,
        max_display: int = 8,
    ) -> dict[str, Any]:
        """Compute TreeSHAP explanations."""
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # Handle binary classification where shap_values is a list or 3D array
        if isinstance(shap_values, list):
            vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        elif len(getattr(shap_values, "shape", [])) == 3:
            vals = shap_values[:, :, 1]
        else:
            vals = shap_values

        mean_abs_shap = np.mean(np.abs(vals), axis=0)
        feature_importance = pd.DataFrame({
            "feature": X_sample.columns,
            "mean_abs_shap": mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        top_features = feature_importance.head(max_display).to_dict(orient="records")
        for f in top_features:
            f["mean_abs_shap"] = round(float(f["mean_abs_shap"]), 4)

        return {
            "top_features": top_features,
            "base_value": round(float(np.mean(explainer.expected_value)), 4),
        }
