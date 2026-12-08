"""Shared helpers for the clustering stage."""
from __future__ import annotations
import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None) -> dict:
    with open(path or Path(__file__).resolve().parent / "config.json", "r", encoding="utf-8-sig") as f:
        return json.load(f)


def setup_logging(rel_log: str) -> None:
    p = ROOT / rel_log
    p.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                        handlers=[logging.FileHandler(p, encoding="utf-8"), logging.StreamHandler()], force=True)