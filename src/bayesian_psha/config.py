"""Configuration loader, deterministic RNG seeding, and structured logging."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration (defaults to configs/prod.yaml or BES_CONFIG env var)."""
    if config_path is None:
        config_path = os.environ.get("BES_CONFIG", str(PROJECT_ROOT / "configs" / "prod.yaml"))
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(path)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def seed_everything(seed: int) -> np.random.Generator:
    """Fix Python, NumPy legacy, and NumPy Generator RNG seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    return np.random.default_rng(seed)


def setup_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Configure console + file progress logger in logs/."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        if log_file is not None:
            lpath = Path(log_file)
            lpath.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(lpath, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger
