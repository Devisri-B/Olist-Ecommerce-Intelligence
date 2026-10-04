"""Standalone execution script for the Enterprise Causal Decision Engine.

Usage:
    python scripts/run_causal_engine.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.causal.engine import run_all  # noqa: E402

if __name__ == "__main__":
    run_all()
