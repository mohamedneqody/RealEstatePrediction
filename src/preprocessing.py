"""
preprocessing.py
=================
Data cleaning, validation, and the encoding/scaling pipeline.

Covers:
    * Missing value handling
    * Duplicate removal
    * Outlier detection & removal (IQR method)
    * Data validation / data-quality report
    * A scikit-learn ``ColumnTransformer`` combining One-Hot Encoding for
      categoricals with a configurable numeric scaler (Standard / MinMax /
      Robust - all three are implemented; the pipeline picks one via
      ``scaler_kind`` since chaining three different global scalers on the
      same numeric columns simultaneously would be mathematically redundant
      and is not how production pipelines are actually built).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from src.config import METRICS_DIR, TARGET_COLUMN
from src.utils import get_logger, save_json, timed_step

logger = get_logger(__name__)


@dataclass
class DataQualityReport:
    """Structured summary of a data-quality pass, saved to JSON."""

    n_rows_before: int
    n_rows_after: int
    duplicates_removed: int
    outliers_removed: int
    missing_values_before: Dict[str, int]
    missing_values_after: Dict[str, int]
    missing_value_strategy: Dict[str, str] = field(default_factory=dict)
    validation_issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return self.__dict__


def validate_schema(df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> List[str]:
    """
    Run basic sanity checks on the raw DataFrame.

    Args:
        df: Raw input DataFrame.
        target_column: Name of the regression target.

    Returns:
        A list of human-readable validation issues found (empty if none).
    """
    issues: List[str] = []

    if target_column not in df.columns:
        issues.append(f"Target column '{target_column}' is missing.")
    elif not pd.api.types.is_numeric_dtype(df[target_column]):
        issues.append(f"Target column '{target_column}' is not numeric.")
    elif (df[target_column] <= 0).any():
        issues.append("Target column contains non-positive values.")

    if df.empty:
        issues.append("DataFrame is empty.")

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        issues.append(f"Constant / zero-variance columns found: {constant_cols}")

    if issues:
        for issue in issues:
            logger.warning("Validation issue: %s", issue)
    else:
        logger.info("Schema validation passed with no issues.")
    return issues


def handle_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Impute missing values: median for numeric columns, mode for categoricals.

    Args:
        df: Input DataFrame (may contain NaNs).

    Returns:
        Tuple of (imputed DataFrame, dict mapping column -> strategy used).
    """
    df = df.copy()
    strategy: Dict[str, str] = {}

    for col in df.columns:
        n_missing = df[col].isna().sum()
        if n_missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            fill_value = df[col].median()
            df[col] = df[col].fillna(fill_value)
            strategy[col] = f"median ({fill_value:.2f})"
        else:
            fill_value = df[col].mode(dropna=True)
            fill_value = fill_value.iloc[0] if not fill_value.empty else "Unknown"
            df[col] = df[col].fillna(fill_value)
            strategy[col] = f"mode ({fill_value})"
        logger.info("Imputed %d missing values in '%s' using %s", n_missing, col, strategy[col])

    return df, strategy


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows."""
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_removed = n_before - len(df)
    logger.info("Removed %d duplicate rows", n_removed)
    return df, n_removed


def remove_outliers_iqr(
    df: pd.DataFrame, columns: List[str], iqr_multiplier: float = 1.5
) -> Tuple[pd.DataFrame, int]:
    """
    Remove rows that are outliers (IQR method) on any of the given columns.

    Args:
        df: Input DataFrame.
        columns: Numeric columns to check for outliers.
        iqr_multiplier: Multiplier applied to the IQR to define fences.

    Returns:
        Tuple of (filtered DataFrame, number of rows removed).
    """
    n_before = len(df)
    mask = pd.Series(True, index=df.index)

    for col in columns:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        col_mask = df[col].between(lower, upper)
        mask &= col_mask

    df_clean = df.loc[mask].reset_index(drop=True)
    n_removed = n_before - len(df_clean)
    logger.info("Removed %d outlier rows across %d columns", n_removed, len(columns))
    return df_clean, n_removed


def clean_data(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    outlier_columns: List[str] | None = None,
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """
    Full cleaning pipeline: validate -> impute -> dedupe -> remove outliers.

    Args:
        df: Raw input DataFrame.
        target_column: Regression target column name.
        outlier_columns: Numeric columns to run IQR outlier removal on.
            Defaults to the target column plus all numeric feature columns.

    Returns:
        Tuple of (cleaned DataFrame, DataQualityReport).
    """
    with timed_step("Data cleaning"):
        n_rows_before = len(df)
        missing_before = df.isna().sum().to_dict()

        issues = validate_schema(df, target_column)

        df_imputed, strategy = handle_missing_values(df)
        df_deduped, n_dupes = remove_duplicates(df_imputed)

        if outlier_columns is None:
            outlier_columns = [target_column] + df_deduped.select_dtypes(
                include=[np.number]
            ).columns.drop(target_column, errors="ignore").tolist()

        df_clean, n_outliers = remove_outliers_iqr(df_deduped, outlier_columns)

        missing_after = df_clean.isna().sum().to_dict()

        report = DataQualityReport(
            n_rows_before=n_rows_before,
            n_rows_after=len(df_clean),
            duplicates_removed=n_dupes,
            outliers_removed=n_outliers,
            missing_values_before={k: int(v) for k, v in missing_before.items()},
            missing_values_after={k: int(v) for k, v in missing_after.items()},
            missing_value_strategy=strategy,
            validation_issues=issues,
        )
        save_json(report.to_dict(), METRICS_DIR / "data_quality_report.json")

    return df_clean, report


def build_preprocessing_pipeline(
    numeric_features: List[str],
    categorical_features: List[str],
    scaler_kind: str = "standard",
) -> ColumnTransformer:
    """
    Build a scikit-learn ``ColumnTransformer`` that one-hot encodes
    categoricals and scales numeric features.

    Args:
        numeric_features: Names of numeric feature columns.
        categorical_features: Names of categorical feature columns.
        scaler_kind: One of ``"standard"``, ``"minmax"``, ``"robust"``.

    Returns:
        An unfitted ``ColumnTransformer``.
    """
    scalers = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
    }
    if scaler_kind not in scalers:
        raise ValueError(f"scaler_kind must be one of {list(scalers)}, got '{scaler_kind}'")

    numeric_pipeline = Pipeline(steps=[("scaler", scalers[scaler_kind])])
    categorical_pipeline = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def build_ordinal_pipeline(ordinal_features: List[str], categories: List[List[str]]) -> Pipeline:
    """
    Build an OrdinalEncoder pipeline for features with a natural order
    (e.g. quality tiers). Provided separately from the main ColumnTransformer
    since it needs an explicit category order per column.

    Args:
        ordinal_features: Column names to ordinally encode.
        categories: List of ordered category lists, one per column.

    Returns:
        A Pipeline wrapping an ``OrdinalEncoder``.
    """
    return Pipeline(
        steps=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=categories, handle_unknown="use_encoded_value", unknown_value=-1
                ),
            )
        ]
    )


def target_encode(
    df: pd.DataFrame, column: str, target: str, smoothing: float = 10.0
) -> pd.Series:
    """
    Smoothed target encoding for a categorical column (mean of the target per
    category, shrunk toward the global mean to reduce overfitting on rare
    categories).

    Args:
        df: DataFrame containing ``column`` and ``target``.
        column: Categorical column to encode.
        target: Numeric target column.
        smoothing: Higher values shrink category means harder toward the
            global mean (regularization strength).

    Returns:
        A Series of encoded values aligned to ``df``'s index.
    """
    global_mean = df[target].mean()
    stats = df.groupby(column)[target].agg(["mean", "count"])
    smoothed = (stats["mean"] * stats["count"] + global_mean * smoothing) / (
        stats["count"] + smoothing
    )
    return df[column].map(smoothed).fillna(global_mean)
