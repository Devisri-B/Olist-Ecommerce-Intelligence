"""Download the real Olist Brazilian E-Commerce dataset from Kaggle.

Requires Kaggle API credentials at ~/.kaggle/kaggle.json (see README).
No synthetic data is used anywhere in this project.

Usage:
    python -m src.data.download
"""
from __future__ import annotations

import subprocess
import sys

from src import config
from src.utils import get_logger

log = get_logger("data.download")


def already_downloaded() -> bool:
    return all((config.RAW_DIR / f).exists() for f in config.RAW_FILES.values())


def download() -> None:
    if already_downloaded():
        log.info("Raw data already present in %s — skipping download.", config.RAW_DIR)
        return

    log.info("Downloading %s via Kaggle API ...", config.KAGGLE_DATASET)
    cmd = [
        "kaggle", "datasets", "download",
        "-d", config.KAGGLE_DATASET,
        "-p", str(config.RAW_DIR),
        "--unzip",
    ]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        log.error("Kaggle CLI not found. Install with `pip install kaggle` and add "
                  "~/.kaggle/kaggle.json.")
        sys.exit(1)
    except subprocess.CalledProcessError as exc:
        log.error("Kaggle download failed (%s). Check your API credentials.", exc)
        sys.exit(1)

    missing = [f for f in config.RAW_FILES.values() if not (config.RAW_DIR / f).exists()]
    if missing:
        log.error("Download finished but files are missing: %s", missing)
        sys.exit(1)
    log.info("Download complete — %d files in %s", len(config.RAW_FILES), config.RAW_DIR)


if __name__ == "__main__":
    download()
