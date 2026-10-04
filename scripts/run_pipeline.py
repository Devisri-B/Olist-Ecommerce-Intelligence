"""One-command end-to-end pipeline.

    python scripts/run_pipeline.py            # full run
    python scripts/run_pipeline.py --fast     # skip the heavy GenAI embedding step

Runs: download -> features -> analytics -> segmentation -> satisfaction ->
forecast -> recommender -> sentiment -> ab_test -> (rag index).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python scripts/x.py`

from src.utils import get_logger

log = get_logger("pipeline")


def main(fast: bool = False):
    t0 = time.time()
    from src.data import build_features, download
    download.download()
    build_features.build_all()

    from src.analytics import kpis
    from src.causal import engine as causal_engine
    from src.experiments import ab_test
    from src.models import forecast, satisfaction
    from src.nlp import sentiment
    from src.recommender import recommender
    from src.segmentation import rfm

    steps = [
        ("analytics/KPIs", kpis.run),
        ("segmentation/RFM", rfm.run),
        ("model/satisfaction", satisfaction.run),
        ("model/forecast", forecast.run),
        ("recommender", recommender.run),
        ("nlp/sentiment", sentiment.run),
        ("experiments/ab_test", ab_test.run),
        ("causal/decision_engine", causal_engine.run_all),
    ]
    for name, fn in steps:
        log.info("=== %s ===", name)
        fn()

    if not fast:
        log.info("=== genai/rag index ===")
        from src.genai import rag
        rag.build_index()

    log.info("Pipeline finished in %.0fs", time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip GenAI embedding index")
    main(**vars(ap.parse_args()))
