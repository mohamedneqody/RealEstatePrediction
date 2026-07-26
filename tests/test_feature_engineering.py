"""Unit tests for src/feature_engineering.py"""

import pandas as pd
import pytest

from src.feature_engineering import (
    add_distance_category,
    add_house_age_features,
    add_location_score,
    add_luxury_score,
    add_neighborhood_encoding,
    add_price_per_area,
    add_quality_index,
    add_room_density,
    engineer_features,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "area_sqft": [1000.0, 2000.0],
            "bedrooms": [2, 4],
            "bathrooms": [1, 3],
            "garage_spaces": [1, 2],
            "has_garden": [1, 0],
            "has_pool": [0, 1],
            "house_age": [5, 40],
            "overall_quality": [6, 9],
            "distance_to_city_km": [1.5, 15.0],
            "neighborhood": ["Downtown", "Rural"],
            "school_rating": [8.0, 5.0],
            "crime_index": [20.0, 60.0],
            "renovated": [0, 1],
            "sale_price": [300000.0, 450000.0],
        }
    )


def test_add_house_age_features_creates_category(sample_df):
    out = add_house_age_features(sample_df)
    assert "age_category" in out.columns
    assert out["age_category"].iloc[0] == "new"


def test_add_luxury_score_is_higher_for_more_amenities(sample_df):
    out = add_luxury_score(sample_df)
    # Row 1 has pool + more garage/bathrooms/quality -> should score higher.
    assert out["luxury_score"].iloc[1] > out["luxury_score"].iloc[0]


def test_add_room_density_no_division_by_zero():
    df = pd.DataFrame({"area_sqft": [0], "bedrooms": [3], "bathrooms": [2]})
    out = add_room_density(df)
    assert out["room_density"].iloc[0] == 0


def test_add_price_per_area_only_with_target(sample_df):
    out = add_price_per_area(sample_df, target_column="sale_price")
    assert "price_per_sqft" in out.columns
    assert out["price_per_sqft"].iloc[0] == pytest.approx(300.0)

    out_no_target = add_price_per_area(sample_df.drop(columns=["sale_price"]), target_column=None)
    assert "price_per_sqft" not in out_no_target.columns


def test_add_quality_index_bounded_between_0_and_1(sample_df):
    out = add_quality_index(sample_df)
    assert out["quality_index"].between(0, 1).all()


def test_add_location_score_bounded_between_0_and_1(sample_df):
    out = add_location_score(sample_df)
    assert out["location_score"].between(0, 1).all()


def test_add_neighborhood_encoding_creates_frequency_column(sample_df):
    out = add_neighborhood_encoding(sample_df)
    assert "neighborhood_frequency" in out.columns
    assert out["neighborhood_frequency"].between(0, 1).all()


def test_add_distance_category_buckets_correctly(sample_df):
    out = add_distance_category(sample_df)
    assert out["distance_category"].iloc[0] == "urban_core"
    assert out["distance_category"].iloc[1] == "far_suburb"


def test_engineer_features_adds_multiple_columns(sample_df):
    out = engineer_features(sample_df, target_column="sale_price")
    assert out.shape[1] > sample_df.shape[1]
    # No leakage: price_per_sqft should not be added by default.
    assert "price_per_sqft" not in out.columns
