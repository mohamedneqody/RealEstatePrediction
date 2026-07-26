"""
train.py
========
Model zoo, cross-validation, Bayesian hyperparameter optimization (Optuna),
and ensemble construction (Voting, Stacking, Blending).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import (
    CV_FOLDS,
    CV_REPEATS,
    ENSEMBLE_TOP_K,
    MODELS_DIR,
    OPTUNA_N_TRIALS,
    OPTUNA_TIMEOUT_SECONDS,
    OPTUNA_TUNED_MODELS,
    RANDOM_STATE,
)
from src.utils import get_logger, save_model, timed_step

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def get_model_registry() -> Dict[str, Any]:
    """
    Instantiate every candidate regressor with sane default hyperparameters.

    Returns:
        Dict mapping model name -> unfitted estimator instance.
    """
    return {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "lasso": Lasso(alpha=0.01, random_state=RANDOM_STATE, max_iter=5000),
        "elastic_net": ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=RANDOM_STATE, max_iter=5000),
        "decision_tree": DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
        "random_forest": RandomForestRegressor(
            n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE
        ),
        "adaboost": AdaBoostRegressor(n_estimators=200, learning_rate=0.05, random_state=RANDOM_STATE),
        "xgboost": XGBRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "svr": SVR(kernel="rbf", C=10.0, epsilon=0.1),
        "knn": KNeighborsRegressor(n_neighbors=8, weights="distance"),
    }


def cross_validate_model(
    model: Any, X: pd.DataFrame, y: pd.Series, repeated: bool = False
) -> Dict[str, float]:
    """
    Run K-Fold (or Repeated K-Fold) cross-validation and report RMSE / R^2.

    Args:
        model: An unfitted scikit-learn-compatible estimator or pipeline.
        X: Feature matrix.
        y: Target vector.
        repeated: Whether to use RepeatedKFold instead of plain KFold.

    Returns:
        Dict with mean/std RMSE and mean/std R^2 across folds.
    """
    cv = (
        RepeatedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE)
        if repeated
        else KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    )
    neg_mse_scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1)
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring="r2", n_jobs=-1)
    rmse_scores = np.sqrt(-neg_mse_scores)

    return {
        "cv_rmse_mean": float(rmse_scores.mean()),
        "cv_rmse_std": float(rmse_scores.std()),
        "cv_r2_mean": float(r2_scores.mean()),
        "cv_r2_std": float(r2_scores.std()),
    }


# --------------------------------------------------------------------------- #
# Optuna Bayesian hyperparameter search spaces
# --------------------------------------------------------------------------- #
def _optuna_objective(trial: optuna.Trial, model_name: str, X: pd.DataFrame, y: pd.Series) -> float:
    """Objective function Optuna minimizes: mean CV RMSE for a given model family."""
    if model_name == "random_forest":
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600),
            max_depth=trial.suggest_int("max_depth", 4, 20),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 12),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 8),
            max_features=trial.suggest_float("max_features", 0.4, 1.0),
        )
        model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)

    elif model_name == "gradient_boosting":
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
        )
        model = GradientBoostingRegressor(random_state=RANDOM_STATE, **params)

    elif model_name == "xgboost":
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 700),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            gamma=trial.suggest_float("gamma", 0.0, 5.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        )
        model = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **params)

    else:
        raise ValueError(f"No Optuna search space defined for '{model_name}'")

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    neg_mse = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1)
    return float(np.sqrt(-neg_mse).mean())


def tune_model_with_optuna(
    model_name: str, X: pd.DataFrame, y: pd.Series, n_trials: int = OPTUNA_N_TRIALS
) -> Tuple[Any, Dict[str, Any], float]:
    """
    Run Bayesian hyperparameter optimization (Optuna TPE sampler) for one model.

    Args:
        model_name: One of ``config.OPTUNA_TUNED_MODELS``.
        X: Training features.
        y: Training target.
        n_trials: Number of Optuna trials.

    Returns:
        Tuple of (best fitted-ready estimator instance, best params dict, best RMSE).
    """
    with timed_step(f"Optuna tuning: {model_name}"):
        sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(
            lambda trial: _optuna_objective(trial, model_name, X, y),
            n_trials=n_trials,
            timeout=OPTUNA_TIMEOUT_SECONDS,
            show_progress_bar=False,
        )
        best_params = study.best_params
        logger.info("Best %s params: %s (RMSE=%.2f)", model_name, best_params, study.best_value)

        if model_name == "random_forest":
            best_model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **best_params)
        elif model_name == "gradient_boosting":
            best_model = GradientBoostingRegressor(random_state=RANDOM_STATE, **best_params)
        elif model_name == "xgboost":
            best_model = XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **best_params)
        else:
            raise ValueError(model_name)

    return best_model, best_params, study.best_value


def build_voting_ensemble(estimators: List[Tuple[str, Any]]) -> VotingRegressor:
    """Build an (unweighted) averaging VotingRegressor from named estimators."""
    return VotingRegressor(estimators=estimators, n_jobs=-1)


def build_stacking_ensemble(
    estimators: List[Tuple[str, Any]], final_estimator: Any | None = None
) -> StackingRegressor:
    """
    Build a StackingRegressor: base models' out-of-fold predictions feed a
    meta-learner (Ridge by default - a smooth, low-variance choice for the
    meta-level).
    """
    final_estimator = final_estimator or Ridge(alpha=1.0, random_state=RANDOM_STATE)
    return StackingRegressor(
        estimators=estimators, final_estimator=final_estimator, cv=CV_FOLDS, n_jobs=-1
    )


class BlendingRegressor:
    """
    A simple holdout-based blending ensemble.

    Unlike stacking (which uses out-of-fold CV predictions from the full
    training set), blending trains base models on a training split and fits
    the meta-learner on their predictions for a held-out blend split. This is
    lighter-weight than stacking and a common alternative in Kaggle-style
    pipelines.
    """

    def __init__(self, base_estimators: List[Tuple[str, Any]], meta_estimator: Any | None = None):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator or Ridge(alpha=1.0, random_state=RANDOM_STATE)
        self._fitted_base: List[Tuple[str, Any]] = []

    def fit(self, X_train, y_train, X_blend, y_blend) -> "BlendingRegressor":
        """Fit base models on the train split, then the meta-model on blend-split predictions."""
        blend_preds = np.zeros((len(X_blend), len(self.base_estimators)))
        self._fitted_base = []
        for i, (name, model) in enumerate(self.base_estimators):
            model.fit(X_train, y_train)
            blend_preds[:, i] = model.predict(X_blend)
            self._fitted_base.append((name, model))
        self.meta_estimator.fit(blend_preds, y_blend)
        return self

    def predict(self, X) -> np.ndarray:
        base_preds = np.column_stack([model.predict(X) for _, model in self._fitted_base])
        return self.meta_estimator.predict(base_preds)


def train_all_models(
    X_train: pd.DataFrame, y_train: pd.Series, tune: bool = True
) -> Dict[str, Dict[str, Any]]:
    """
    Fit every model in the registry (with Optuna tuning for the configured
    tree-boosting models) and cross-validate each one.

    Args:
        X_train: Training feature matrix (already preprocessed/encoded).
        y_train: Training target vector.
        tune: Whether to run Optuna tuning for ``OPTUNA_TUNED_MODELS``.

    Returns:
        Dict mapping model name -> {"model": fitted estimator,
                                     "cv_metrics": {...},
                                     "params": {...}}.
    """
    registry = get_model_registry()
    results: Dict[str, Dict[str, Any]] = {}

    for name, model in registry.items():
        with timed_step(f"Training + CV: {name}"):
            if tune and name in OPTUNA_TUNED_MODELS:
                model, params, _ = tune_model_with_optuna(name, X_train, y_train)
            else:
                params = model.get_params()

            cv_metrics = cross_validate_model(model, X_train, y_train, repeated=(name == "xgboost"))
            model.fit(X_train, y_train)

            results[name] = {"model": model, "cv_metrics": cv_metrics, "params": params}
            save_model(model, MODELS_DIR / f"{name}.joblib")
            logger.info(
                "%-20s CV RMSE=%.2f (+/-%.2f) | CV R2=%.3f",
                name,
                cv_metrics["cv_rmse_mean"],
                cv_metrics["cv_rmse_std"],
                cv_metrics["cv_r2_mean"],
            )

    return results


def select_top_k_models(
    results: Dict[str, Dict[str, Any]], k: int = ENSEMBLE_TOP_K
) -> List[Tuple[str, Any]]:
    """Pick the k best-performing models (lowest CV RMSE) to feed the ensembles."""
    ranked = sorted(results.items(), key=lambda kv: kv[1]["cv_metrics"]["cv_rmse_mean"])
    top = ranked[:k]
    logger.info("Top %d models selected for ensembling: %s", k, [n for n, _ in top])
    return [(name, res["model"]) for name, res in top]
