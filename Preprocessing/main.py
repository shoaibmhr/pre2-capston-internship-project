"""Preprocessing entry point.

Summarization was run on Kaggle (notebook in this folder) and post-processed with finalize_summaries.py.
This script runs the feature engineering stage:  python Preprocessing/main.py
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import features

STAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STAGE_DIR.parent


def load_config(path=None) -> dict:
    with open(path or STAGE_DIR / "config.json", "r", encoding="utf-8-sig") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="Path to config.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    log_path = PROJECT_ROOT / cfg["paths"]["log_file"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()], force=True)
    features.run(cfg)


if __name__ == "__main__":
    main()