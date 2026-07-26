"""
main.py
=======
End-to-end pipeline orchestrator for the Enterprise Real Estate Price
Prediction System.

Run:
    python main.py                # full run (all models, Optuna tuning on)
    python main.py --quick        # fast smoke-test run (no tuning, fewer trials)
    python main.py --no-shap      # skip the SHAP explainability step
"""

from __future__ import annotations

import argparse
import time

from sklearn.model_selection import train_test_split

from src import config
from src.data_loader import load_raw_data
from src.evaluate import evaluate_all_models, residual_normality_test
from src.explainability import run_full_explainability_report
from src.feature_engineering import engineer_features
from src.preprocessing import build_preprocessing_pipeline, clean_data
from src.train import (
    build_stacking_ensemble,
    build_voting_ensemble,
    select_top_k_models,
    train_all_models,
)
from src.utils import get_logger, save_dataframe, save_model, timed_step
from src.visualization import (
    plot_actual_vs_predicted,
    plot_model_comparison,
    plot_prediction_error,
    plot_qq,
    plot_residual_histogram,
    plot_residuals,
    run_full_eda,
)

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real Estate Price Prediction pipeline")
    parser.add_argument("--quick", action="store_true", help="Fast run: skip Optuna tuning")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP explainability step")
    parser.add_argument("--no-eda", action="store_true", help="Skip EDA figure generation")
    return parser.parse_args()


def run_pipeline(quick: bool = False, run_shap: bool = True, run_eda: bool = True) -> None:
    pipeline_start = time.perf_counter()
    logger.info("=" * 70)
    logger.info("ENTERPRISE REAL ESTATE PRICE PREDICTION - PIPELINE START")
    logger.info("=" * 70)

    # ---------------------------------------------------------------- #
    # 1. Load data
    # ---------------------------------------------------------------- #
    with timed_step("Load raw data"):
        raw_df = load_raw_data()

    # ---------------------------------------------------------------- #
    # 2. Clean data
    # ---------------------------------------------------------------- #
    clean_df, quality_report = clean_data(raw_df)
    logger.info(
        "Data quality: %d -> %d rows (%d dupes, %d outliers removed)",
        quality_report.n_rows_before,
        quality_report.n_rows_after,
        quality_report.duplicates_removed,
        quality_report.outliers_removed,
    )

    # ---------------------------------------------------------------- #
    # 3. EDA (on the cleaned data)
    # ---------------------------------------------------------------- #
    if run_eda:
        with timed_step("Exploratory Data Analysis"):
            run_full_eda(clean_df)

    # ---------------------------------------------------------------- #
    # 4. Feature engineering
    # ---------------------------------------------------------------- #
    featured_df = engineer_features(clean_df, target_column=config.TARGET_COLUMN)
    save_dataframe(featured_df, config.PROCESSED_DATA_DIR / "featured_data.csv")

    # ---------------------------------------------------------------- #
    # 5. Train / test split
    # ---------------------------------------------------------------- #
    y = featured_df[config.TARGET_COLUMN]
    X_raw = featured_df.drop(columns=[config.TARGET_COLUMN])

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    logger.info("Train/test split: %d train rows, %d test rows", len(X_train_raw), len(X_test_raw))

    # ---------------------------------------------------------------- #
    # 6. Preprocessing pipeline (fit on train only - no leakage)
    # ---------------------------------------------------------------- #
    numeric_features = X_train_raw.select_dtypes(include="number").columns.tolist()
    categorical_features = X_train_raw.select_dtypes(include="object").columns.tolist()

    preprocessor = build_preprocessing_pipeline(
        numeric_features, categorical_features, scaler_kind="standard"
    )
    with timed_step("Fit preprocessing pipeline"):
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)

    feature_names = preprocessor.get_feature_names_out().tolist()
    import pandas as pd  # local import to keep top-level imports lean

    X_train = pd.DataFrame(X_train, columns=feature_names, index=X_train_raw.index)
    X_test = pd.DataFrame(X_test, columns=feature_names, index=X_test_raw.index)

    save_model(preprocessor, config.MODELS_DIR / "preprocessor.joblib")

    # ---------------------------------------------------------------- #
    # 7 + 8 + 9. Train every model (with CV + Optuna tuning) & evaluate
    # ---------------------------------------------------------------- #
    results = train_all_models(X_train, y_train, tune=not quick)
    fitted_models = {name: res["model"] for name, res in results.items()}

    # ---------------------------------------------------------------- #
    # 7b. Ensembles (Voting + Stacking) built from the top-K individual models
    # ---------------------------------------------------------------- #
    top_estimators = select_top_k_models(results, k=config.ENSEMBLE_TOP_K)

    with timed_step("Fit Voting ensemble"):
        voting = build_voting_ensemble(top_estimators)
        voting.fit(X_train, y_train)
        fitted_models["voting_ensemble"] = voting
        save_model(voting, config.MODELS_DIR / "voting_ensemble.joblib")

    with timed_step("Fit Stacking ensemble"):
        stacking = build_stacking_ensemble(top_estimators)
        stacking.fit(X_train, y_train)
        fitted_models["stacking_ensemble"] = stacking
        save_model(stacking, config.MODELS_DIR / "stacking_ensemble.joblib")

    # ---------------------------------------------------------------- #
    # 9. Evaluate every model + ensemble on the held-out test set
    # ---------------------------------------------------------------- #
    leaderboard = evaluate_all_models(fitted_models, X_test, y_test)
    save_dataframe(leaderboard, config.METRICS_DIR / "model_leaderboard.csv")
    plot_model_comparison(leaderboard)
    logger.info("\n%s", leaderboard.to_string(index=False))

    best_model_name = leaderboard.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    save_model(best_model, config.MODELS_DIR / "best_model.joblib")
    logger.info("Best model: %s -> saved as models/best_model.joblib", best_model_name)

    # ---------------------------------------------------------------- #
    # 11. Error analysis for the best model
    # ---------------------------------------------------------------- #
    y_pred_best = best_model.predict(X_test)
    residuals_best = y_test.values - y_pred_best

    with timed_step("Error analysis plots"):
        plot_actual_vs_predicted(y_test.values, y_pred_best, best_model_name)
        plot_residuals(y_pred_best, residuals_best, best_model_name)
        plot_residual_histogram(residuals_best, best_model_name)
        plot_qq(residuals_best, best_model_name)
        plot_prediction_error(y_test.values, y_pred_best, best_model_name)

    normality = residual_normality_test(residuals_best)
    logger.info("Residual normality (Shapiro-Wilk): %s", normality)

    # ---------------------------------------------------------------- #
    # 10. Explainable AI (SHAP) on the best tree-based model
    # ---------------------------------------------------------------- #
    if run_shap:
        shap_target_name = (
            config.SHAP_MODEL_NAME if config.SHAP_MODEL_NAME in fitted_models else best_model_name
        )
        with timed_step(f"SHAP explainability ({shap_target_name})"):
            top_features = run_full_explainability_report(
                fitted_models[shap_target_name], X_test, shap_target_name
            )
            save_dataframe(top_features, config.METRICS_DIR / "shap_top_features.csv")
            logger.info("Top SHAP features:\n%s", top_features.to_string(index=False))

    elapsed = time.perf_counter() - pipeline_start
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE in %.1fs. Best model: %s", elapsed, best_model_name)
    logger.info("Leaderboard   -> reports/metrics/model_leaderboard.csv")
    logger.info("Figures       -> reports/figures/")
    logger.info("Models        -> models/")
    logger.info("Run the dashboard with: streamlit run dashboard/app.py")
    logger.info("=" * 70)


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(quick=args.quick, run_shap=not args.no_shap, run_eda=not args.no_eda)
