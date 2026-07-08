"""
Forecasting Metrics
===================
Computes regression metrics for time-series forecasting evaluation.
Calculates MAE, RMSE, SMAPE, NRMSE, and R2 score.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, explained_variance_score


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(mean_absolute_error(y_true, y_pred))


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error."""
    return float(mean_squared_error(y_true, y_pred))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))





def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R^2 Score (Coefficient of Determination)."""
    # If variance is 0, r2 is not well-defined. Return 0.0 or handle.
    if np.var(y_true) == 0:
        return 0.0
    return float(r2_score(y_true, y_pred))


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (SMAPE)."""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denominator != 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100)


def compute_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Root Mean Squared Error (NRMSE). Normalized by range."""
    rmse = compute_rmse(y_true, y_pred)
    data_range = np.max(y_true) - np.min(y_true)
    if data_range == 0:
        return 0.0
    return float(rmse / data_range)


def compute_explained_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Explained Variance Score."""
    if np.var(y_true) == 0:
        return 0.0
    return float(explained_variance_score(y_true, y_pred))


def compute_forecast_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Forecast Bias (Mean Forecast Error)."""
    return float(np.mean(y_pred - y_true))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, feature_names: list) -> dict:
    """Compute all metrics for each feature and overall."""
    # Flatten 3D arrays to 2D for metric calculation
    if len(y_true.shape) == 3:
        y_true_flat = y_true.reshape(-1, y_true.shape[-1])
        y_pred_flat = y_pred.reshape(-1, y_pred.shape[-1])
    else:
        y_true_flat = y_true
        y_pred_flat = y_pred

    metrics = {}
    
    # Overall metrics across all features
    metrics["overall_mse"] = compute_mse(y_true_flat, y_pred_flat)
    metrics["overall_mae"] = compute_mae(y_true_flat, y_pred_flat)
    metrics["overall_rmse"] = compute_rmse(y_true_flat, y_pred_flat)
    metrics["overall_r2"] = compute_r2(y_true_flat, y_pred_flat)
    metrics["overall_smape"] = compute_smape(y_true_flat, y_pred_flat)
    metrics["overall_nrmse"] = compute_nrmse(y_true_flat, y_pred_flat)
    metrics["overall_explained_variance"] = compute_explained_variance(y_true_flat, y_pred_flat)
    metrics["overall_forecast_bias"] = compute_forecast_bias(y_true_flat, y_pred_flat)
    
    # Per-feature metrics
    for i, feature in enumerate(feature_names):
        metrics[f"{feature}_mse"] = compute_mse(y_true_flat[:, i], y_pred_flat[:, i])
        metrics[f"{feature}_mae"] = compute_mae(y_true_flat[:, i], y_pred_flat[:, i])
        metrics[f"{feature}_rmse"] = compute_rmse(y_true_flat[:, i], y_pred_flat[:, i])
        metrics[f"{feature}_r2"] = compute_r2(y_true_flat[:, i], y_pred_flat[:, i])
        metrics[f"{feature}_smape"] = compute_smape(y_true_flat[:, i], y_pred_flat[:, i])
        metrics[f"{feature}_nrmse"] = compute_nrmse(y_true_flat[:, i], y_pred_flat[:, i])
        metrics[f"{feature}_bias"] = compute_forecast_bias(y_true_flat[:, i], y_pred_flat[:, i])
        
    return metrics
