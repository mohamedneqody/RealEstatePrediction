"""
data_loader.py
===============
Loads the raw housing dataset.

Two sources are supported, chosen automatically:

1. **Real data** - if the user drops a CSV (e.g. Kaggle "House Prices -
   Advanced Regression Techniques" or the Ames Housing dataset) at
   ``data/raw/housing.csv`` with a numeric target column, it is used as-is.

2. **Synthetic fallback** - if no real CSV is present (or the environment has
   no internet access to fetch one), a realistic synthetic housing dataset is
   generated with true underlying structure (non-linear price relationships,
   correlated features, noise, categorical neighborhoods, missing values and
   outliers injected on purpose) so every downstream step - cleaning, EDA,
   modeling, tuning, ensembling, SHAP - has genuine signal to work with.

This keeps the whole project 100% runnable offline while still being a
drop-in for real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import RAW_CSV_PATH, RANDOM_STATE, SYNTHETIC_N_SAMPLES, TARGET_COLUMN
from src.utils import get_logger

logger = get_logger(__name__)


def _generate_synthetic_housing_data(
    n_samples: int = SYNTHETIC_N_SAMPLES, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """
    Generate a realistic synthetic housing dataset.

    The target (``sale_price``) is built from a non-linear combination of the
    features plus noise, so models genuinely have to learn interactions
    (area x quality, age decay, location premium, etc.) rather than fit a
    trivial linear map.

    Args:
        n_samples: Number of rows to generate.
        random_state: Seed for reproducibility.

    Returns:
        A DataFrame with realistic housing features and a ``sale_price`` column.
    """
    rng = np.random.default_rng(random_state)

    neighborhoods = ["Downtown", "Suburb_A", "Suburb_B", "Rural", "Waterfront", "Uptown"]
    neighborhood_premium = {
        "Downtown": 1.25,
        "Suburb_A": 1.0,
        "Suburb_B": 0.95,
        "Rural": 0.75,
        "Waterfront": 1.55,
        "Uptown": 1.15,
    }

    area_sqft = rng.gamma(shape=9.0, scale=180, size=n_samples).clip(400, 6000)
    bedrooms = rng.integers(1, 7, size=n_samples)
    bathrooms = np.clip(np.round(bedrooms * rng.uniform(0.4, 0.9, n_samples)), 1, 6)
    garage_spaces = rng.integers(0, 4, size=n_samples)
    has_garden = rng.binomial(1, 0.55, size=n_samples)
    has_pool = rng.binomial(1, 0.12, size=n_samples)
    house_age = rng.gamma(shape=2.2, scale=9, size=n_samples).clip(0, 100)
    overall_quality = rng.integers(1, 11, size=n_samples)  # 1 (poor) - 10 (excellent)
    distance_to_city_km = rng.gamma(shape=2.0, scale=6.0, size=n_samples).clip(0.2, 60)
    neighborhood = rng.choice(neighborhoods, size=n_samples)
    school_rating = np.clip(rng.normal(6.5, 1.8, n_samples), 1, 10)
    crime_index = np.clip(rng.normal(45, 20, n_samples), 1, 100)
    lot_size_sqft = area_sqft * rng.uniform(1.1, 2.5, n_samples)
    renovated = rng.binomial(1, 0.3, size=n_samples)

    premium = np.array([neighborhood_premium[n] for n in neighborhood])

    base_price = (
        80.0 * area_sqft
        + 4200 * bedrooms
        + 6800 * bathrooms
        + 3500 * garage_spaces
        + 9000 * has_garden
        + 22000 * has_pool
        + 3200 * (overall_quality**1.6)
        - 650 * house_age
        + 4800 * renovated
        + 1800 * school_rating**1.3
        - 900 * crime_index
        - 950 * distance_to_city_km
        + 0.35 * lot_size_sqft
    )
    base_price = base_price * premium
    noise = rng.normal(0, base_price.std() * 0.12, n_samples)
    sale_price = np.clip(base_price + noise, 25_000, None)

    df = pd.DataFrame(
        {
            "area_sqft": area_sqft.round(1),
            "bedrooms": bedrooms,
            "bathrooms": bathrooms.astype(int),
            "garage_spaces": garage_spaces,
            "has_garden": has_garden,
            "has_pool": has_pool,
            "house_age": house_age.round(1),
            "overall_quality": overall_quality,
            "distance_to_city_km": distance_to_city_km.round(2),
            "neighborhood": neighborhood,
            "school_rating": school_rating.round(2),
            "crime_index": crime_index.round(1),
            "lot_size_sqft": lot_size_sqft.round(1),
            "renovated": renovated,
            TARGET_COLUMN: sale_price.round(0),
        }
    )

    # Inject realistic imperfections so the cleaning step has real work to do.
    missing_cols = ["school_rating", "crime_index", "garage_spaces", "lot_size_sqft"]
    for col in missing_cols:
        mask = rng.random(n_samples) < 0.04
        df.loc[mask, col] = np.nan

    # Inject a handful of duplicate rows.
    dup_idx = rng.choice(df.index, size=max(1, n_samples // 200), replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    # Inject a handful of extreme outliers.
    outlier_idx = rng.choice(df.index, size=max(1, n_samples // 250), replace=False)
    df.loc[outlier_idx, TARGET_COLUMN] *= rng.uniform(3.5, 5.0, len(outlier_idx))

    logger.info("Generated synthetic dataset: %d rows, %d cols", *df.shape)
    return df


def load_raw_data() -> pd.DataFrame:
    """
    Load the raw housing dataset from disk, or generate a synthetic one.

    Returns:
        Raw (uncleaned) housing DataFrame including the target column.
    """
    if RAW_CSV_PATH.exists():
        logger.info("Loading real dataset from %s", RAW_CSV_PATH)
        df = pd.read_csv(RAW_CSV_PATH)
        if TARGET_COLUMN not in df.columns:
            raise ValueError(
                f"'{TARGET_COLUMN}' not found in {RAW_CSV_PATH}. "
                f"Rename your target column or update TARGET_COLUMN in config.py."
            )
        return df

    logger.warning(
        "No file found at %s - generating an offline synthetic housing "
        "dataset instead. Drop a real CSV there to use real data.",
        RAW_CSV_PATH,
    )
    df = _generate_synthetic_housing_data()
    df.to_csv(RAW_CSV_PATH, index=False)
    logger.info("Synthetic dataset cached to %s for future runs", RAW_CSV_PATH)
    return df


if __name__ == "__main__":
    data = load_raw_data()
    print(data.head())
    print(data.shape)
