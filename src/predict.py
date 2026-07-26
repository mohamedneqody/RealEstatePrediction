"""
predict.py
==========
Inference-time utilities: load a persisted model + preprocessor and score
new, raw house records (as used by the Streamlit dashboard and any batch
scoring job).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.feature_engineering import engineer_features
from src.utils import get_logger, load_model

logger = get_logger(__name__)


class HousePricePredictor:
    """
    Wraps a fitted preprocessor + model so raw feature dictionaries can be
    scored directly, without the caller needing to know about encoding,
    scaling, or feature engineering.
    """

    def __init__(
        self,
        model_path: str = str(MODELS_DIR / "best_model.joblib"),
        preprocessor_path: str = str(MODELS_DIR / "preprocessor.joblib"),
    ):
        self.model = load_model(model_path)
        self.preprocessor = load_model(preprocessor_path)
        logger.info("Loaded model from %s and preprocessor from %s", model_path, preprocessor_path)

    def predict_one(self, raw_record: Dict[str, Any]) -> float:
        """
        Predict the sale price for a single raw house record.

        Args:
            raw_record: Dict of raw feature values, e.g.
                {"area_sqft": 1800, "bedrooms": 3, "bathrooms": 2, ...}.

        Returns:
            Predicted sale price (float).
        """
        df = pd.DataFrame([raw_record])
        df = engineer_features(df, target_column=None, include_price_per_area=False)
        X = self.preprocessor.transform(df)
        prediction = self.model.predict(X)[0]
        return float(prediction)

    def predict_batch(self, raw_df: pd.DataFrame) -> np.ndarray:
        """
        Predict sale prices for a batch of raw house records.

        Args:
            raw_df: DataFrame of raw (unencoded) feature columns.

        Returns:
            Array of predicted sale prices.
        """
        df = engineer_features(raw_df, target_column=None, include_price_per_area=False)
        X = self.preprocessor.transform(df)
        return self.model.predict(X)

    def predict_with_confidence(
        self, raw_record: Dict[str, Any], n_estimators_subset: int = 50
    ) -> Dict[str, float]:
        """
        Predict with an approximate confidence interval.

        For tree-ensemble models, uses the spread of individual tree
        predictions as an uncertainty proxy. Falls back to a fixed
        percentage band for models without an ``estimators_`` attribute.

        Args:
            raw_record: Dict of raw feature values.
            n_estimators_subset: Max number of trees to sample for the interval.

        Returns:
            Dict with ``prediction``, ``lower_bound``, ``upper_bound``, and
            ``confidence_pct``.
        """
        df = pd.DataFrame([raw_record])
        df = engineer_features(df, target_column=None, include_price_per_area=False)
        X = self.preprocessor.transform(df)

        point_prediction = float(self.model.predict(X)[0])

        estimators = getattr(self.model, "estimators_", None)
        if estimators is not None:
            tree_preds = []
            for est in estimators[:n_estimators_subset]:
                try:
                    tree_preds.append(float(est.predict(X)[0]))
                except Exception:  # pragma: no cover - defensive
                    continue
            if tree_preds:
                std = float(np.std(tree_preds))
                lower, upper = point_prediction - 1.96 * std, point_prediction + 1.96 * std
                confidence_pct = max(0.0, 100.0 - (std / max(point_prediction, 1)) * 100)
                return {
                    "prediction": point_prediction,
                    "lower_bound": max(0.0, lower),
                    "upper_bound": upper,
                    "confidence_pct": round(confidence_pct, 1),
                }

        # Fallback: fixed +/-10% band for models without an ensemble spread.
        return {
            "prediction": point_prediction,
            "lower_bound": point_prediction * 0.9,
            "upper_bound": point_prediction * 1.1,
            "confidence_pct": 80.0,
        }
