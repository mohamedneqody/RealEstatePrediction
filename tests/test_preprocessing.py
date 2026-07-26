"""Unit tests for src/preprocessing.py"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    build_preprocessing_pipeline,
    clean_data,
    handle_missing_values,
    remove_duplicates,
    remove_outliers_iqr,
    target_encode,
    validate_schema,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "area_sqft": [1000, 1200, np.nan, 1500, 1000, 100000],  # includes NaN + outlier + dup
            "neighborhood": ["A", "B", "A", np.nan, "A", "B"],
            "sale_price": [200000, 240000, 210000, 300000, 200000, 5000000],
        }
    )


def test_validate_schema_flags_missing_target():
    df = pd.DataFrame({"area_sqft": [1, 2, 3]})
    issues = validate_schema(df, target_column="sale_price")
    assert any("missing" in issue.lower() for issue in issues)


def test_validate_schema_passes_clean_data():
    df = pd.DataFrame({"sale_price": [100, 200, 300], "area_sqft": [1, 2, 3]})
    issues = validate_schema(df, target_column="sale_price")
    assert issues == []


def test_handle_missing_values_imputes_numeric_with_median(sample_df):
    imputed, strategy = handle_missing_values(sample_df)
    assert imputed["area_sqft"].isna().sum() == 0
    assert "area_sqft" in strategy


def test_handle_missing_values_imputes_categorical_with_mode(sample_df):
    imputed, strategy = handle_missing_values(sample_df)
    assert imputed["neighborhood"].isna().sum() == 0
    assert "neighborhood" in strategy


def test_remove_duplicates_drops_exact_dupes():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
    deduped, n_removed = remove_duplicates(df)
    assert n_removed == 1
    assert len(deduped) == 2


def test_remove_outliers_iqr_removes_extreme_value():
    df = pd.DataFrame({"price": [100, 105, 98, 102, 99, 100000]})
    filtered, n_removed = remove_outliers_iqr(df, columns=["price"])
    assert n_removed == 1
    assert 100000 not in filtered["price"].values


def test_clean_data_end_to_end(sample_df):
    cleaned, report = clean_data(sample_df, target_column="sale_price")
    assert cleaned.isna().sum().sum() == 0
    assert report.n_rows_after <= report.n_rows_before
    assert report.duplicates_removed >= 0


def test_build_preprocessing_pipeline_transforms_shapes():
    df = pd.DataFrame(
        {
            "area_sqft": [1000.0, 1200.0, 1500.0, 1300.0],
            "neighborhood": ["A", "B", "A", "C"],
        }
    )
    pipeline = build_preprocessing_pipeline(["area_sqft"], ["neighborhood"], scaler_kind="standard")
    transformed = pipeline.fit_transform(df)
    # 1 numeric + 3 one-hot categories = 4 output columns
    assert transformed.shape == (4, 4)


def test_build_preprocessing_pipeline_invalid_scaler_raises():
    with pytest.raises(ValueError):
        build_preprocessing_pipeline(["x"], ["y"], scaler_kind="not_a_scaler")


def test_target_encode_shrinks_toward_global_mean():
    df = pd.DataFrame({"cat": ["A", "A", "A", "B"], "target": [100, 100, 100, 500]})
    encoded = target_encode(df, column="cat", target="target", smoothing=10.0)
    global_mean = df["target"].mean()
    # Category "B" has only 1 observation -> should be pulled toward the global mean.
    b_encoded_value = encoded[df["cat"] == "B"].iloc[0]
    assert abs(b_encoded_value - global_mean) < abs(500 - global_mean)
