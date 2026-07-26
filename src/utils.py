"""
utils.py
========
Shared, dependency-light helper functions used across the pipeline:
logging setup, JSON/CSV/joblib IO helpers, and small numeric utilities.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import joblib
import pandas as pd

from src.config import LOG_FORMAT, LOG_LEVEL


def get_logger(name: str) -> logging.Logger:
    """
    Create (or fetch) a module-level logger with a consistent format.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        A configured ``logging.Logger`` instance that writes to stdout.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(LOG_LEVEL)
        logger.propagate = False
    return logger


logger = get_logger(__name__)


@contextmanager
def timed_step(step_name: str) -> Iterator[None]:
    """
    Context manager that logs how long a pipeline step took.

    Example:
        >>> with timed_step("Training Random Forest"):
        ...     model.fit(X, y)
    """
    start = time.perf_counter()
    logger.info("START | %s", step_name)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("DONE  | %s | %.2fs", step_name, elapsed)


def save_json(obj: Dict[str, Any], path: Path) -> None:
    """Serialize a dictionary to a JSON file, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    logger.info("Saved JSON -> %s", path)


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataframe(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Save a DataFrame to CSV, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    logger.info("Saved CSV -> %s (%d rows, %d cols)", path, *df.shape)


def save_model(model: Any, path: Path) -> None:
    """Persist a fitted model / pipeline with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model -> %s", path)


def load_model(path: Path) -> Any:
    """Load a joblib-persisted model / pipeline."""
    return joblib.load(path)


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if it doesn't already exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path
