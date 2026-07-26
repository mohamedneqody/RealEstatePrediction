"""
config.py
=========
Centralized configuration for the Enterprise Real Estate Price Prediction System.

Every path, hyperparameter search space, model list, and reporting option is
defined here so the rest of the codebase never hard-codes a "magic" value.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


# --------------------------------------------------------------------------- #
# Project root & directory layout
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"

MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"

for _dir in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
# The pipeline supports two data sources, selected automatically at runtime:
#   1. A real CSV dropped by the user into data/raw/housing.csv
#      (e.g. the Kaggle "House Prices" or Ames Housing dataset).
#   2. A synthetic-but-realistic housing dataset generated on the fly,
#      used as an offline fallback so the whole pipeline is always runnable
#      even with no internet access (see src/data_loader.py).
RAW_CSV_PATH: Path = RAW_DATA_DIR / "housing.csv"
SYNTHETIC_N_SAMPLES: int = 6000
TARGET_COLUMN: str = "sale_price"

TEST_SIZE: float = 0.2
VALIDATION_SIZE: float = 0.15  # carved out of the training split, used for blending

# --------------------------------------------------------------------------- #
# Figure export settings
# --------------------------------------------------------------------------- #
FIGURE_DPI: int = 300
FIGURE_FORMATS: List[str] = ["png"]  # add "svg", "pdf" here if you want triple-export
FIGURE_STYLE: str = "seaborn-v0_8-whitegrid"

# --------------------------------------------------------------------------- #
# Cross validation
# --------------------------------------------------------------------------- #
CV_FOLDS: int = 5
CV_REPEATS: int = 2

# --------------------------------------------------------------------------- #
# Optuna (Bayesian hyperparameter optimization)
# --------------------------------------------------------------------------- #
OPTUNA_N_TRIALS: int = 30
OPTUNA_TIMEOUT_SECONDS: int = 300
# Models that get full Bayesian tuning (the most impactful, tree-based learners).
# Linear-family and instance-based models are cheap enough to tune with a
# lightweight grid instead (see train.py), which keeps total runtime sane.
OPTUNA_TUNED_MODELS: List[str] = ["random_forest", "gradient_boosting", "xgboost"]

# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #
# NOTE ON SCOPE: LightGBM and CatBoost are intentionally omitted. They require
# extra native binary dependencies that are not guaranteed to build in every
# environment; the model registry below already covers 12 strong, diverse
# regressors (linear, regularized-linear, tree, ensemble, boosting, kernel,
# and instance-based families), which is enough to build a meaningful
# comparison + ensemble without risking a broken install.
MODEL_NAMES: List[str] = [
    "linear_regression",
    "ridge",
    "lasso",
    "elastic_net",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "adaboost",
    "xgboost",
    "svr",
    "knn",
]

ENSEMBLE_TOP_K: int = 5  # how many of the best individual models feed the ensembles

# --------------------------------------------------------------------------- #
# Explainability
# --------------------------------------------------------------------------- #
SHAP_SAMPLE_SIZE: int = 300  # subsample for SHAP (keeps KernelExplainer fast)
SHAP_MODEL_NAME: str = "xgboost"  # which trained model gets explained

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


@dataclass
class Paths:
    """Convenience bundle of frequently used paths."""

    root: Path = ROOT_DIR
    raw: Path = RAW_DATA_DIR
    processed: Path = PROCESSED_DATA_DIR
    external: Path = EXTERNAL_DATA_DIR
    models: Path = MODELS_DIR
    figures: Path = FIGURES_DIR
    metrics: Path = METRICS_DIR


PATHS = Paths()
