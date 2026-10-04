"""Enterprise Causal Decision Engine & Experimentation Platform."""
from __future__ import annotations

from src.causal.campaign_simulation import generate_campaign_data
from src.causal.cuped import CUPEDEngine, SequentialTestEngine
from src.causal.monitoring import (
    DataDriftMonitor,
    ExplainabilityEngine,
    compute_psi,
    compute_wasserstein,
)
from src.causal.observational import (
    CounterfactualPolicySimulator,
    DoublyRobustEstimator,
    InverseProbabilityWeighting,
    PropensityScoreMatching,
    PropensityScoreModel,
)
from src.causal.uplift import (
    SLearner,
    TLearner,
    UpliftEvaluator,
    UpliftSegmenter,
    XLearner,
)

__all__ = [
    "CUPEDEngine",
    "SequentialTestEngine",
    "generate_campaign_data",
    "SLearner",
    "TLearner",
    "XLearner",
    "UpliftEvaluator",
    "UpliftSegmenter",
    "PropensityScoreModel",
    "PropensityScoreMatching",
    "InverseProbabilityWeighting",
    "DoublyRobustEstimator",
    "CounterfactualPolicySimulator",
    "DataDriftMonitor",
    "ExplainabilityEngine",
    "compute_psi",
    "compute_wasserstein",
]
