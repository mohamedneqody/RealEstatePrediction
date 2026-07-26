"""Unit tests for src/evaluate.py"""

import numpy as np
import pytest

from src.evaluate import adjusted_r2_score, compute_all_metrics


def test_perfect_predictions_give_perfect_metrics():
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = y_true.copy()
    metrics = compute_all_metrics(y_true, y_pred, n_features=2)
    assert metrics["MAE"] == pytest.approx(0.0)
    assert metrics["RMSE"] == pytest.approx(0.0)
    assert metrics["R2"] == pytest.approx(1.0)
    assert metrics["MAPE"] == pytest.approx(0.0)


def test_compute_all_metrics_returns_expected_keys():
    y_true = np.array([100.0, 150.0, 200.0, 250.0, 300.0])
    y_pred = np.array([110.0, 140.0, 210.0, 240.0, 320.0])
    metrics = compute_all_metrics(y_true, y_pred, n_features=3)
    expected_keys = {
        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "Adjusted_R2",
        "MAPE",
        "Median_Absolute_Error",
        "Explained_Variance",
        "Max_Error",
    }
    assert expected_keys.issubset(metrics.keys())
    assert metrics["RMSE"] >= metrics["MAE"]  # RMSE >= MAE always holds


def test_adjusted_r2_is_lower_than_r2_with_many_features():
    r2 = 0.9
    adj = adjusted_r2_score(r2, n_samples=20, n_features=10)
    assert adj < r2


def test_adjusted_r2_handles_degenerate_case_gracefully():
    # n_samples - n_features - 1 <= 0 should not raise, just fall back to r2.
    result = adjusted_r2_score(0.8, n_samples=5, n_features=10)
    assert result == 0.8
