"""Tests for CUPED variance reduction and sequential testing engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.causal.cuped import CUPEDEngine, SequentialTestEngine


def test_cuped_variance_reduction():
    rng = np.random.default_rng(42)
    n = 2000
    x = rng.normal(50, 10, size=n)
    # y strongly correlated with x (rho ~ 0.8)
    y = 2.0 * x + rng.normal(0, 10, size=n)
    treatment = rng.binomial(1, 0.5, size=n)
    # Add true treatment effect of +5.0
    y += 5.0 * treatment

    df = pd.DataFrame({"metric": y, "baseline_x": x, "treatment": treatment})

    engine = CUPEDEngine(target_col="metric", covariate_cols="baseline_x", treatment_col="treatment")
    results = engine.evaluate_experiment(df)

    # Variance must be strictly reduced
    var_red = results["variance_reduction"]["variance_reduction_pct"]
    assert var_red > 40.0, f"Expected >40% variance reduction, got {var_red}%"
    assert results["variance_reduction"]["runtime_saved_pct"] == var_red

    # Treatment effect should remain unbiased around ~5.0
    assert 4.0 <= results["cuped_adjusted"]["absolute_diff"] <= 6.0

    # Standard error of CUPED estimate must be lower than raw estimate
    assert results["cuped_adjusted"]["std_error"] < results["unadjusted"]["std_error"]


def test_cuped_multivariate():
    rng = np.random.default_rng(42)
    n = 1500
    x1 = rng.normal(10, 2, size=n)
    x2 = rng.normal(30, 5, size=n)
    y = 1.5 * x1 + 0.8 * x2 + rng.normal(0, 5, size=n)
    treatment = rng.binomial(1, 0.5, size=n)

    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "treatment": treatment})
    engine = CUPEDEngine(target_col="y", covariate_cols=["x1", "x2"], treatment_col="treatment")
    eval_res = engine.evaluate_experiment(df)

    assert len(engine.theta_) == 2
    assert eval_res["variance_reduction"]["variance_reduction_pct"] > 30.0


def test_simulate_cuped_power_curve():
    sim = CUPEDEngine.simulate_cuped_power_curve(
        baseline_mean=100.0,
        baseline_std=40.0,
        correlation=0.70,
        mde_rel=0.05,
        alpha=0.05,
        power=0.80,
    )
    # rho = 0.70 implies variance reduction of ~49%
    assert 45.0 <= sim["sample_reduction_pct"] <= 55.0
    assert sim["cuped_required_n_per_arm"] < sim["raw_required_n_per_arm"]
    assert len(sim["correlation_sweep"]) == 20


def test_msprt_sequential_monitoring():
    rng = np.random.default_rng(42)
    # High effect size should trigger early stopping
    ctrl = rng.normal(0, 1, size=500)
    treat = rng.normal(0.6, 1, size=500)

    msprt = SequentialTestEngine.msprt_statistic(ctrl, treat, alpha=0.05)
    assert msprt["n_observations"] == 500
    assert msprt["boundary_threshold"] == 20.0
    assert msprt["early_stopping_triggered"] is True
    assert msprt["stopped_at_step"] is not None


def test_obrien_fleming_alpha_spending():
    looks = [0.25, 0.50, 0.75, 1.00]
    bounds = SequentialTestEngine.obrien_fleming_alpha_spending(looks, overall_alpha=0.05)

    assert len(bounds) == 4
    # Cumulative alpha must be monotonically increasing and bounded by 0.05
    cum_alphas = [b["cumulative_alpha_spent"] for b in bounds]
    for i in range(len(cum_alphas) - 1):
        assert cum_alphas[i] <= cum_alphas[i + 1]
    assert cum_alphas[-1] <= 0.05001
