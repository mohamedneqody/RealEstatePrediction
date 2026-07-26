"""
explainability.py
==================
SHAP-based explainable AI: global feature importance and local
(per-prediction) explanations.

Scope note: force/decision/interaction plots are Plotly/JS-rendered and
awkward to export as static files; this module covers the figures that are
most useful for a static report and a Streamlit dashboard - summary
(beeswarm), bar feature importance, a single-instance waterfall, and a
dependence plot for the top feature. The underlying ``shap.Explanation``
object is also returned so any additional SHAP plot type can be produced
ad hoc (e.g. in the dashboard or a notebook).
"""

from __future__ import annotations

from typing import Any, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import FIGURE_DPI, FIGURES_DIR, SHAP_SAMPLE_SIZE
from src.utils import get_logger

logger = get_logger(__name__)


def build_shap_explainer(model: Any, X_background: pd.DataFrame) -> shap.Explainer:
    """
    Build the appropriate SHAP explainer for a model.

    Uses the fast TreeExplainer for tree-based models and falls back to the
    model-agnostic (but slower) generic Explainer otherwise.

    Args:
        model: Fitted estimator.
        X_background: Background/reference dataset for the explainer.

    Returns:
        A fitted ``shap.Explainer``.
    """
    tree_based = any(
        keyword in type(model).__name__
        for keyword in ("Forest", "Tree", "Boost", "XGB", "GradientBoosting", "AdaBoost")
    )
    if tree_based:
        try:
            return shap.TreeExplainer(model)
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("TreeExplainer failed (%s); falling back to generic Explainer.", exc)

    background = shap.sample(X_background, min(len(X_background), 100), random_state=42)
    return shap.Explainer(model.predict, background)


def compute_shap_values(
    model: Any, X: pd.DataFrame, sample_size: int = SHAP_SAMPLE_SIZE
) -> shap.Explanation:
    """
    Compute SHAP values for a (subsampled) dataset.

    Args:
        model: Fitted estimator.
        X: Feature matrix to explain.
        sample_size: Max number of rows to explain (SHAP scales poorly on
            very large datasets, especially with model-agnostic explainers).

    Returns:
        A ``shap.Explanation`` object.
    """
    X_sample = X.sample(min(len(X), sample_size), random_state=42)
    explainer = build_shap_explainer(model, X)
    explanation = explainer(X_sample)
    logger.info("Computed SHAP values for %d samples, %d features", *X_sample.shape)
    return explanation


def plot_shap_summary(explanation: shap.Explanation, model_name: str) -> None:
    """SHAP beeswarm summary plot: feature impact + direction across samples."""
    fig = plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(explanation, show=False)
    plt.title(f"SHAP Summary (Beeswarm) - {model_name}")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / f"shap_summary_{model_name}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_shap_bar_importance(explanation: shap.Explanation, model_name: str) -> None:
    """SHAP mean(|value|) bar chart - global feature importance ranking."""
    fig = plt.figure(figsize=(8, 6))
    shap.plots.bar(explanation, show=False)
    plt.title(f"SHAP Feature Importance - {model_name}")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / f"shap_bar_{model_name}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_shap_waterfall(explanation: shap.Explanation, model_name: str, index: int = 0) -> None:
    """SHAP waterfall plot explaining a single prediction in detail."""
    fig = plt.figure(figsize=(9, 6))
    shap.plots.waterfall(explanation[index], show=False)
    plt.title(f"SHAP Waterfall (sample #{index}) - {model_name}")
    plt.tight_layout()
    fig.savefig(
        FIGURES_DIR / f"shap_waterfall_{model_name}.png", dpi=FIGURE_DPI, bbox_inches="tight"
    )
    plt.close(fig)


def plot_shap_dependence(
    explanation: shap.Explanation, feature: str, model_name: str
) -> None:
    """SHAP dependence plot: how a single feature's SHAP value varies with its own magnitude."""
    fig = plt.figure(figsize=(8, 6))
    shap.plots.scatter(explanation[:, feature], show=False)
    plt.title(f"SHAP Dependence - {feature} - {model_name}")
    plt.tight_layout()
    fig.savefig(
        FIGURES_DIR / f"shap_dependence_{feature}_{model_name}.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close(fig)


def top_shap_features(explanation: shap.Explanation, top_n: int = 10) -> pd.DataFrame:
    """
    Rank features by mean absolute SHAP value.

    Args:
        explanation: A ``shap.Explanation`` object.
        top_n: Number of top features to return.

    Returns:
        DataFrame with columns ``feature`` and ``mean_abs_shap``, sorted descending.
    """
    mean_abs = np.abs(explanation.values).mean(axis=0)
    df = pd.DataFrame({"feature": explanation.feature_names, "mean_abs_shap": mean_abs})
    return df.sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)


def run_full_explainability_report(
    model: Any, X: pd.DataFrame, model_name: str, instance_index: int = 0
) -> pd.DataFrame:
    """
    Generate the full SHAP explainability figure suite for one model.

    Args:
        model: Fitted estimator.
        X: Feature matrix (preprocessed, same columns the model was trained on).
        model_name: Name used in plot titles / filenames.
        instance_index: Which sampled row to explain in the waterfall plot.

    Returns:
        Top-10 global feature importance DataFrame.
    """
    explanation = compute_shap_values(model, X)
    plot_shap_summary(explanation, model_name)
    plot_shap_bar_importance(explanation, model_name)
    plot_shap_waterfall(explanation, model_name, index=instance_index)

    top_features = top_shap_features(explanation)
    top_feature_name = top_features.iloc[0]["feature"]
    plot_shap_dependence(explanation, top_feature_name, model_name)

    logger.info("SHAP explainability report generated for %s", model_name)
    return top_features
