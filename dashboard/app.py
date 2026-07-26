"""
dashboard/app.py
=================
Streamlit dashboard for the Enterprise Real Estate Price Prediction System.

Run with:
    streamlit run dashboard/app.py

Lets a user enter house characteristics and returns:
    * Predicted price
    * An approximate confidence interval
    * A SHAP-based explanation of the prediction
    * Global feature importance for the underlying model
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

# Make `src` importable when run as `streamlit run dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import MODELS_DIR, TARGET_COLUMN  # noqa: E402
from src.explainability import build_shap_explainer  # noqa: E402
from src.feature_engineering import engineer_features  # noqa: E402
from src.utils import load_model  # noqa: E402

st.set_page_config(page_title="Real Estate Price Predictor", page_icon="\U0001F3E1", layout="wide")


@st.cache_resource
def load_artifacts():
    """Load the trained model + preprocessor once and cache them across reruns."""
    model_path = MODELS_DIR / "best_model.joblib"
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    if not model_path.exists() or not preprocessor_path.exists():
        return None, None
    model = load_model(model_path)
    preprocessor = load_model(preprocessor_path)
    return model, preprocessor


def main() -> None:
    st.title("\U0001F3E1 Enterprise Real Estate Price Prediction")
    st.caption(
        "Enter the property details in the sidebar to get an instant price estimate, "
        "confidence range, and an explanation of what drove the prediction."
    )

    model, preprocessor = load_artifacts()
    if model is None:
        st.error(
            "No trained model found. Run `python main.py` first to train and save "
            "`models/best_model.joblib` and `models/preprocessor.joblib`."
        )
        st.stop()

    st.sidebar.header("Property Details")
    area_sqft = st.sidebar.number_input("Area (sqft)", min_value=300, max_value=10000, value=1800, step=50)
    bedrooms = st.sidebar.slider("Bedrooms", 1, 8, 3)
    bathrooms = st.sidebar.slider("Bathrooms", 1, 6, 2)
    garage_spaces = st.sidebar.slider("Garage spaces", 0, 4, 1)
    has_garden = st.sidebar.checkbox("Has garden", value=True)
    has_pool = st.sidebar.checkbox("Has pool", value=False)
    house_age = st.sidebar.slider("House age (years)", 0, 100, 15)
    overall_quality = st.sidebar.slider("Overall quality (1-10)", 1, 10, 6)
    distance_to_city_km = st.sidebar.slider("Distance to city center (km)", 0.0, 60.0, 8.0)
    neighborhood = st.sidebar.selectbox(
        "Neighborhood", ["Downtown", "Suburb_A", "Suburb_B", "Rural", "Waterfront", "Uptown"]
    )
    school_rating = st.sidebar.slider("School rating (1-10)", 1.0, 10.0, 6.5)
    crime_index = st.sidebar.slider("Crime index (1-100, lower is safer)", 1.0, 100.0, 40.0)
    lot_size_sqft = st.sidebar.number_input("Lot size (sqft)", min_value=300, max_value=20000, value=3200)
    renovated = st.sidebar.checkbox("Recently renovated", value=False)

    raw_record = {
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "garage_spaces": garage_spaces,
        "has_garden": int(has_garden),
        "has_pool": int(has_pool),
        "house_age": house_age,
        "overall_quality": overall_quality,
        "distance_to_city_km": distance_to_city_km,
        "neighborhood": neighborhood,
        "school_rating": school_rating,
        "crime_index": crime_index,
        "lot_size_sqft": lot_size_sqft,
        "renovated": int(renovated),
    }

    predict_clicked = st.sidebar.button("Predict Price", type="primary", use_container_width=True)

    if predict_clicked:
        df = pd.DataFrame([raw_record])
        df_featured = engineer_features(df, target_column=None, include_price_per_area=False)
        X = preprocessor.transform(df_featured)
        X_df = pd.DataFrame(X, columns=preprocessor.get_feature_names_out())

        prediction = float(model.predict(X_df)[0])

        # Approximate confidence interval from tree-ensemble spread, if available.
        estimators = getattr(model, "estimators_", None)
        if estimators is not None:
            import numpy as np

            tree_preds = []
            for est in estimators[:50]:
                try:
                    tree_preds.append(float(est.predict(X_df)[0]))
                except Exception:
                    continue
            std = float(np.std(tree_preds)) if tree_preds else prediction * 0.05
        else:
            std = prediction * 0.06
        lower, upper = max(0.0, prediction - 1.96 * std), prediction + 1.96 * std
        confidence_pct = max(0.0, min(99.0, 100 - (std / max(prediction, 1)) * 100))

        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Price", f"${prediction:,.0f}")
        col2.metric("Estimated Range", f"${lower:,.0f} - ${upper:,.0f}")
        col3.metric("Confidence", f"{confidence_pct:.0f}%")

        st.divider()
        st.subheader("Why this price? (SHAP explanation)")

        with st.spinner("Computing SHAP explanation..."):
            try:
                explainer = build_shap_explainer(model, X_df)
                explanation = explainer(X_df)

                fig = plt.figure(figsize=(9, 4))
                shap.plots.waterfall(explanation[0], show=False)
                st.pyplot(fig, clear_figure=True)

                st.subheader("Global Feature Importance")
                fig2 = plt.figure(figsize=(9, 5))
                shap.plots.bar(explanation, show=False)
                st.pyplot(fig2, clear_figure=True)
            except Exception as exc:  # pragma: no cover - defensive UI guard
                st.warning(f"Could not compute SHAP explanation for this model: {exc}")
    else:
        st.info("Set the property details in the sidebar and click **Predict Price**.")


if __name__ == "__main__":
    main()
