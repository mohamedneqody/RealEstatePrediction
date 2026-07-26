"""
evaluate.py
===========
Model evaluation metrics and residual / error-analysis plots.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from src.config import METRICS_DIR
from src.utils import get_logger, save_json

logger = get_logger(__name__)


def adjusted_r2_score(r2: float, n_samples: int, n_features: int) -> float:
    """
    Compute Adjusted R^2, which penalizes R^2 for the number of predictors
    used (plain R^2 never decreases as you add features, even useless ones).

    Args:
        r2: Standard R^2 score.
        n_samples: Number of observations used to compute r2.
        n_features: Number of predictor features in the model.

    Returns:
        Adjusted R^2.
    """
    if n_samples - n_features - 1 <= 0:
        logger.warning("n_samples too small relative to n_features; returning raw R2.")
        return r2
    return 1 - (1 - r2) * (n_samples - 1) / (n_samples - n_features - 1)


def compute_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_features: int
) -> Dict[str, float]:
    """
    Compute the full regression metric suite.

    Args:
        y_true: Ground-truth target values.
        y_pred: Predicted target values.
        n_features: Number of features used by the model (for Adjusted R^2).

    Returns:
        Dict of metric name -> value.
    """
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)

    metrics = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2),
        "Adjusted_R2": float(adjusted_r2_score(r2, len(y_true), n_features)),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred)),
        "Median_Absolute_Error": float(median_absolute_error(y_true, y_pred)),
        "Explained_Variance": float(explained_variance_score(y_true, y_pred)),
        "Max_Error": float(max_error(y_true, y_pred)),
    }
    return metrics


def evaluate_model(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, model_name: str
) -> Dict[str, Any]:
    """
    Predict on the test set and compute the full metric suite for one model.

    Args:
        model: Fitted estimator.
        X_test: Test feature matrix.
        y_test: Test target vector.
        model_name: Name used for logging / report keys.

    Returns:
        Dict with metrics, predictions, and residuals.
    """
    y_pred = model.predict(X_test)
    metrics = compute_all_metrics(y_test.values, y_pred, n_features=X_test.shape[1])
    residuals = y_test.values - y_pred

    logger.info(
        "%-20s RMSE=%.2f | MAE=%.2f | R2=%.3f | MAPE=%.3f",
        model_name,
        metrics["RMSE"],
        metrics["MAE"],
        metrics["R2"],
        metrics["MAPE"],
    )

    return {
        "model_name": model_name,
        "metrics": metrics,
        "y_true": y_test.values,
        "y_pred": y_pred,
        "residuals": residuals,
    }


def evaluate_all_models(
    fitted_models: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """
    Evaluate every fitted model on the test set and return a leaderboard.

    Args:
        fitted_models: Dict mapping model name -> fitted estimator.
        X_test: Test feature matrix.
        y_test: Test target vector.

    Returns:
        DataFrame leaderboard sorted by RMSE ascending.
    """
    rows = []
    all_results: Dict[str, Dict[str, Any]] = {}
    for name, model in fitted_models.items():
        result = evaluate_model(model, X_test, y_test, name)
        all_results[name] = result
        rows.append({"model": name, **result["metrics"]})

    leaderboard = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    save_json(
        {name: res["metrics"] for name, res in all_results.items()},
        METRICS_DIR / "test_set_metrics.json",
    )
    return leaderboard


def residual_normality_test(residuals: np.ndarray) -> Dict[str, float]:
    """
    Shapiro-Wilk test for residual normality (a standard error-analysis
    diagnostic - well-behaved regressions should have ~normal residuals).

    Args:
        residuals: Array of (y_true - y_pred) residuals.

    Returns:
        Dict with the test statistic and p-value.
    """
    sample = residuals if len(residuals) <= 5000 else np.random.choice(residuals, 5000, replace=False)
    stat, p_value = stats.shapiro(sample)
    return {"shapiro_statistic": float(stat), "shapiro_p_value": float(p_value)}
