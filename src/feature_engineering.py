"""
feature_engineering.py
=======================
Domain-driven feature creation for the housing dataset.

Every function takes and returns a DataFrame so transformations can be
composed freely and unit-tested in isolation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import get_logger, timed_step

logger = get_logger(__name__)


def add_house_age_features(df: pd.DataFrame, age_col: str = "house_age") -> pd.DataFrame:
    """Add an age-bucket category on top of the raw numeric house age."""
    df = df.copy()
    df["age_category"] = pd.cut(
        df[age_col],
        bins=[-0.1, 5, 15, 30, 60, np.inf],
        labels=["new", "modern", "established", "older", "historic"],
    ).astype(str)
    return df


def add_luxury_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite 'luxury score': weighted combination of pool, garden, garage,
    quality and bathrooms, capturing amenity richness in a single feature.
    """
    df = df.copy()
    df["luxury_score"] = (
        df.get("has_pool", 0) * 3
        + df.get("has_garden", 0) * 1.5
        + df.get("garage_spaces", 0) * 1.2
        + df.get("overall_quality", 0) * 1.0
        + df.get("bathrooms", 0) * 0.8
    )
    return df


def add_room_density(df: pd.DataFrame) -> pd.DataFrame:
    """Rooms per 1,000 sqft - a proxy for how 'chopped up' vs. open a house is."""
    df = df.copy()
    total_rooms = df.get("bedrooms", 0) + df.get("bathrooms", 0)
    df["room_density"] = np.where(
        df["area_sqft"] > 0, total_rooms / (df["area_sqft"] / 1000.0), 0
    )
    return df


def add_price_per_area(df: pd.DataFrame, target_column: str | None) -> pd.DataFrame:
    """
    Price per square foot. Only computed when the target column is present
    (i.e. at training time) - never leak this at inference time.
    """
    df = df.copy()
    if target_column is not None and target_column in df.columns:
        df["price_per_sqft"] = np.where(
            df["area_sqft"] > 0, df[target_column] / df["area_sqft"], np.nan
        )
    return df


def add_quality_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalized [0, 1] quality index blending overall quality and renovation
    status, penalized slightly by age.
    """
    df = df.copy()
    quality = df.get("overall_quality", 5) / 10.0
    renovation_bonus = df.get("renovated", 0) * 0.1
    age_penalty = np.clip(df.get("house_age", 0) / 200.0, 0, 0.3)
    df["quality_index"] = np.clip(quality + renovation_bonus - age_penalty, 0, 1)
    return df


def add_location_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite location desirability score from school rating, crime index
    (inverted), and proximity to the city center.
    """
    df = df.copy()
    school = df.get("school_rating", 5) / 10.0
    safety = 1 - (df.get("crime_index", 50) / 100.0)
    proximity = 1 / (1 + df.get("distance_to_city_km", 10) / 10.0)
    df["location_score"] = (0.4 * school + 0.35 * safety + 0.25 * proximity).clip(0, 1)
    return df


def add_neighborhood_encoding(df: pd.DataFrame, column: str = "neighborhood") -> pd.DataFrame:
    """Frequency-encode the neighborhood column as an additional numeric signal."""
    df = df.copy()
    if column in df.columns:
        freq = df[column].value_counts(normalize=True)
        df[f"{column}_frequency"] = df[column].map(freq)
    return df


def add_distance_category(df: pd.DataFrame, col: str = "distance_to_city_km") -> pd.DataFrame:
    """Bucket distance-to-city into interpretable categories."""
    df = df.copy()
    if col in df.columns:
        df["distance_category"] = pd.cut(
            df[col],
            bins=[-0.1, 2, 8, 20, np.inf],
            labels=["urban_core", "close_suburb", "far_suburb", "rural"],
        ).astype(str)
    return df


def engineer_features(
    df: pd.DataFrame, target_column: str | None = None, include_price_per_area: bool = False
) -> pd.DataFrame:
    """
    Apply the full feature-engineering pipeline in one call.

    Args:
        df: Cleaned input DataFrame.
        target_column: Name of the target column, if present.
        include_price_per_area: Whether to compute price-per-sqft (training
            time only - it is target-derived and must never be used at
            inference time to avoid leakage).

    Returns:
        DataFrame with all engineered features appended.
    """
    with timed_step("Feature engineering"):
        out = df.copy()
        out = add_house_age_features(out)
        out = add_luxury_score(out)
        out = add_room_density(out)
        out = add_quality_index(out)
        out = add_location_score(out)
        out = add_neighborhood_encoding(out)
        out = add_distance_category(out)
        if include_price_per_area:
            out = add_price_per_area(out, target_column)
        logger.info("Feature engineering added %d new columns", out.shape[1] - df.shape[1])
    return out
