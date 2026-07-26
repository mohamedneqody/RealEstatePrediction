"""
visualization.py
=================
Publication-ready EDA and error-analysis figures, saved automatically to
``reports/figures/`` in the formats configured in ``config.FIGURE_FORMATS``
at ``config.FIGURE_DPI``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")  # headless backend - safe for servers / CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

from src.config import FIGURE_DPI, FIGURE_FORMATS, FIGURES_DIR, TARGET_COLUMN
from src.utils import get_logger

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.autolayout"] = True


def _save_fig(fig: plt.Figure, name: str, subdir: Optional[str] = None) -> None:
    """Save a matplotlib figure in every configured format at the configured DPI."""
    out_dir = FIGURES_DIR / subdir if subdir else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in FIGURE_FORMATS:
        path = out_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=FIGURE_DPI, format=fmt, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure(s): %s.[%s]", name, ",".join(FIGURE_FORMATS))


def plot_price_distribution(df: pd.DataFrame, target: str = TARGET_COLUMN) -> None:
    """Histogram + KDE of the target distribution."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[target], kde=True, ax=ax, color="steelblue")
    ax.set_title("Sale Price Distribution")
    ax.set_xlabel(target)
    _save_fig(fig, "price_distribution")


def plot_numeric_distributions(df: pd.DataFrame, columns: List[str]) -> None:
    """Grid of histograms with KDE overlay for numeric features."""
    n = len(columns)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(columns):
        sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color="teal")
        axes[i].set_title(col)
    for j in range(len(columns), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Feature Distributions", y=1.02, fontsize=14)
    _save_fig(fig, "feature_distributions")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Correlation heatmap across numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(min(1 + 0.6 * len(corr), 16), min(1 + 0.6 * len(corr), 14)))
    sns.heatmap(corr, annot=len(corr) <= 15, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    _save_fig(fig, "correlation_heatmap")


def plot_pairplot(df: pd.DataFrame, columns: List[str], target: str = TARGET_COLUMN) -> None:
    """Pairwise scatter plots for a subset of the most relevant numeric columns."""
    subset = df[columns + [target]].sample(min(len(df), 800), random_state=42)
    grid = sns.pairplot(subset, diag_kind="kde", plot_kws={"alpha": 0.4, "s": 15})
    grid.fig.suptitle("Pair Plot of Key Features", y=1.02)
    for fmt in FIGURE_FORMATS:
        grid.savefig(FIGURES_DIR / f"pairplot.{fmt}", dpi=FIGURE_DPI, format=fmt)
    plt.close(grid.fig)
    logger.info("Saved figure(s): pairplot.[%s]", ",".join(FIGURE_FORMATS))


def plot_scatter_regression(df: pd.DataFrame, x: str, target: str = TARGET_COLUMN) -> None:
    """Scatter + fitted regression line of a feature against the target."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.regplot(
        data=df, x=x, y=target, ax=ax, scatter_kws={"alpha": 0.35, "s": 15}, line_kws={"color": "red"}
    )
    ax.set_title(f"{x} vs {target} (with regression line)")
    _save_fig(fig, f"regplot_{x}")


def plot_violin_box(df: pd.DataFrame, categorical_col: str, target: str = TARGET_COLUMN) -> None:
    """Violin + box plot of the target across a categorical feature's levels."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.violinplot(data=df, x=categorical_col, y=target, ax=axes[0])
    axes[0].set_title(f"{target} distribution by {categorical_col} (Violin)")
    axes[0].tick_params(axis="x", rotation=30)

    sns.boxplot(data=df, x=categorical_col, y=target, ax=axes[1])
    axes[1].set_title(f"{target} distribution by {categorical_col} (Box)")
    axes[1].tick_params(axis="x", rotation=30)
    _save_fig(fig, f"violin_box_{categorical_col}")


def plot_count(df: pd.DataFrame, categorical_col: str) -> None:
    """Bar count plot for a categorical column."""
    fig, ax = plt.subplots(figsize=(7, 5))
    order = df[categorical_col].value_counts().index
    sns.countplot(data=df, x=categorical_col, order=order, hue=categorical_col, ax=ax, palette="viridis", legend=False)
    ax.set_title(f"Count of records by {categorical_col}")
    ax.tick_params(axis="x", rotation=30)
    _save_fig(fig, f"countplot_{categorical_col}")


def plot_missing_value_matrix(df: pd.DataFrame) -> None:
    """Heatmap visualizing the location of missing values across the dataset."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.isna(), cbar=False, cmap="magma", ax=ax)
    ax.set_title("Missing Value Matrix")
    _save_fig(fig, "missing_value_matrix")


def plot_outliers_boxplots(df: pd.DataFrame, columns: List[str]) -> None:
    """Boxplots highlighting outliers for a set of numeric columns."""
    n = len(columns)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(columns):
        sns.boxplot(y=df[col], ax=axes[i], color="salmon")
        axes[i].set_title(f"Outliers: {col}")
    for j in range(len(columns), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Outlier Visualization", y=1.02, fontsize=14)
    _save_fig(fig, "outlier_boxplots")


def run_full_eda(df: pd.DataFrame, target: str = TARGET_COLUMN) -> None:
    """
    Generate the full standard EDA figure suite in one call.

    Args:
        df: (Raw or cleaned) DataFrame to visualize.
        target: Regression target column.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target]
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    plot_price_distribution(df, target)
    plot_numeric_distributions(df, numeric_cols[:9])
    plot_correlation_heatmap(df)
    plot_pairplot(df, numeric_cols[:4], target)
    plot_missing_value_matrix(df)
    plot_outliers_boxplots(df, numeric_cols[:6])

    for col in numeric_cols[:3]:
        plot_scatter_regression(df, col, target)

    for col in categorical_cols[:2]:
        plot_violin_box(df, col, target)
        plot_count(df, col)

    logger.info("Full EDA figure suite generated in %s", FIGURES_DIR)


# --------------------------------------------------------------------------- #
# Error analysis plots (used by evaluate.py / main.py after model fitting)
# --------------------------------------------------------------------------- #
def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    """Scatter of actual vs. predicted values with a perfect-prediction reference line."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true, y_pred, alpha=0.35, s=15, color="steelblue")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Actual vs Predicted - {model_name}")
    ax.legend()
    _save_fig(fig, f"actual_vs_predicted_{model_name}", subdir="error_analysis")


def plot_residuals(y_pred: np.ndarray, residuals: np.ndarray, model_name: str) -> None:
    """Residual scatter plot (predicted value vs. residual)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuals, alpha=0.35, s=15, color="darkorange")
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicted value")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"Residual Plot - {model_name}")
    _save_fig(fig, f"residual_plot_{model_name}", subdir="error_analysis")


def plot_residual_histogram(residuals: np.ndarray, model_name: str) -> None:
    """Histogram of residuals - should look roughly normal & centered at 0."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(residuals, kde=True, ax=ax, color="purple")
    ax.axvline(0, color="red", linestyle="--")
    ax.set_title(f"Residual Distribution - {model_name}")
    _save_fig(fig, f"residual_histogram_{model_name}", subdir="error_analysis")


def plot_qq(residuals: np.ndarray, model_name: str) -> None:
    """QQ plot of residuals against a normal distribution."""
    fig, ax = plt.subplots(figsize=(6, 6))
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title(f"QQ Plot of Residuals - {model_name}")
    _save_fig(fig, f"qq_plot_{model_name}", subdir="error_analysis")


def plot_prediction_error(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    """Prediction error plot: sorted residual magnitude to spot systematic error bands."""
    error = np.abs(y_true - y_pred)
    order = np.argsort(error)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(error)), error[order], color="crimson")
    ax.set_xlabel("Samples sorted by absolute error")
    ax.set_ylabel("Absolute error")
    ax.set_title(f"Prediction Error Curve - {model_name}")
    _save_fig(fig, f"prediction_error_{model_name}", subdir="error_analysis")


def plot_model_comparison(leaderboard: pd.DataFrame) -> None:
    """Bar chart comparing RMSE and R2 across all trained models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sorted_lb = leaderboard.sort_values("RMSE")
    sns.barplot(data=sorted_lb, x="RMSE", y="model", hue="model", ax=axes[0], palette="viridis", legend=False)
    axes[0].set_title("Model Comparison - RMSE (lower is better)")

    sorted_r2 = leaderboard.sort_values("R2", ascending=False)
    sns.barplot(data=sorted_r2, x="R2", y="model", hue="model", ax=axes[1], palette="magma", legend=False)
    axes[1].set_title("Model Comparison - R2 (higher is better)")
    _save_fig(fig, "model_comparison")
