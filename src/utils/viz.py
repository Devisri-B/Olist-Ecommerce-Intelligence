"""Shared matplotlib styling so every figure looks consistent."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless / CI safe
import matplotlib.pyplot as plt

PALETTE = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2"]


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 130,
        "figure.autolayout": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def save(fig, name: str, figures_dir) -> str:
    from pathlib import Path
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)
