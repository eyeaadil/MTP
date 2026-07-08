"""
Evaluator
=========
Orchestrates model evaluation on the test set and calculates metrics.

Handles residual (anchor) targets: the model predicts the deviation from the
last observed value, so the absolute forecast is reconstructed by adding back the
per-window anchor. The naive persistence baseline (repeat last value) is reported
per target and used as the acceptance bar — a useful model must beat it.
"""

import torch
import numpy as np
import pandas as pd
import os
from typing import Tuple, Dict

from preprocessing.data_preprocessing import DataPreprocessor  # type: ignore[import]
from utils.metrics import compute_all_metrics, compute_mae, compute_rmse, compute_smape, compute_nrmse, compute_r2  # type: ignore[import]


class ModelEvaluator:
    """Evaluates Forecast Model predictions on the test set."""

    def __init__(self, model: torch.nn.Module, preprocessor: DataPreprocessor):
        self.model = model
        self.preprocessor = preprocessor



    def _anchor(self, X: torch.Tensor) -> np.ndarray:
        """Last observed (scaled) target values for each window: shape (B, c_out)."""
        out_idx = self.preprocessor.output_indices
        return X.numpy()[:, -1, out_idx]

    def evaluate(self, X_test: torch.Tensor, Y_test: torch.Tensor) -> Tuple[Dict, np.ndarray, np.ndarray]:
        """
        Evaluate the model and return metrics with unscaled truths/predictions.

        Returns:
            metrics dict, unscaled true values (B, L, F), unscaled predictions (B, L, F)
        """
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_test)
            Y_pred = preds[0] if isinstance(preds, tuple) else preds

        y_pred_np = Y_pred.numpy()   # residual (or absolute) scaled
        y_true_np = Y_test.numpy()   # residual (or absolute) scaled
        B, L, F = y_pred_np.shape

        anchor = self._anchor(X_test)  # (B, c_out) scaled

        if self.preprocessor.predict_residual:
            y_pred_abs_scaled = y_pred_np + anchor[:, None, :]
            y_true_abs_scaled = y_true_np + anchor[:, None, :]
        else:
            y_pred_abs_scaled = y_pred_np
            y_true_abs_scaled = y_true_np

        # Persistence baseline: repeat the last observed value (residual == 0).
        naive_abs_scaled = np.repeat(anchor[:, None, :], L, axis=1)

        y_pred_unscaled = self.preprocessor.inverse_transform_y(y_pred_abs_scaled)
        y_true_unscaled = self.preprocessor.inverse_transform_y(y_true_abs_scaled)
        naive_unscaled = self.preprocessor.inverse_transform_y(naive_abs_scaled)

        # Non-negative physical quantities.
        y_pred_unscaled = np.maximum(y_pred_unscaled, 0.0)
        naive_unscaled = np.maximum(naive_unscaled, 0.0)

        metrics = compute_all_metrics(
            y_true_unscaled, y_pred_unscaled, self.preprocessor.output_columns
        )

        # ── Naive persistence baseline (overall + per target) ──────────────
        y_true_flat = y_true_unscaled.reshape(-1, F)
        y_pred_flat = y_pred_unscaled.reshape(-1, F)
        naive_flat = naive_unscaled.reshape(-1, F)

        metrics["naive_baseline_mae"] = compute_mae(y_true_flat, naive_flat)
        metrics["naive_baseline_rmse"] = compute_rmse(y_true_flat, naive_flat)
        metrics["naive_baseline_smape"] = compute_smape(y_true_flat, naive_flat)

        print("\n  [BASELINE COMPARISON — must beat persistence]")
        print(f"    {'Target':22s} {'Model RMSE':>12s} {'Naive RMSE':>12s} {'Skill':>8s}")
        beats = 0
        for i, feat in enumerate(self.preprocessor.output_columns):
            m_rmse = compute_rmse(y_true_flat[:, i], y_pred_flat[:, i])
            n_rmse = compute_rmse(y_true_flat[:, i], naive_flat[:, i])
            metrics[f"{feat}_naive_rmse"] = n_rmse
            # Skill score vs persistence: 1 - model/naive  (>0 means better than naive)
            skill = 1.0 - (m_rmse / n_rmse) if n_rmse > 1e-12 else 0.0
            metrics[f"{feat}_skill_vs_naive"] = skill
            flag = "PASS" if m_rmse < n_rmse else "FAIL"
            if m_rmse < n_rmse:
                beats += 1
            print(f"    {feat:22s} {m_rmse:12.4f} {n_rmse:12.4f} {skill:7.2%}  [{flag}]")
        print(f"    -> Model beats persistence on {beats}/{len(self.preprocessor.output_columns)} targets.")
        print(f"    Overall  Model RMSE: {metrics['overall_rmse']:.4f}  vs  Naive RMSE: {metrics['naive_baseline_rmse']:.4f}")

        # ── Per-horizon metrics ────────────────────────────────────────────
        horizon_records = []
        for h in range(L):
            horizon_records.append({
                "Horizon": h + 1,
                "MAE": compute_mae(y_true_unscaled[:, h, :], y_pred_unscaled[:, h, :]),
                "RMSE": compute_rmse(y_true_unscaled[:, h, :], y_pred_unscaled[:, h, :]),
                "SMAPE": compute_smape(y_true_unscaled[:, h, :], y_pred_unscaled[:, h, :]),
                "R2": compute_r2(y_true_unscaled[:, h, :], y_pred_unscaled[:, h, :]),
            })
        horizon_df = pd.DataFrame(horizon_records)
        os.makedirs("phase3_Generative_AI_Prediction/results", exist_ok=True)
        horizon_df.to_csv("phase3_Generative_AI_Prediction/results/forecast_horizon_metrics.csv", index=False)
        horizon_df.to_csv("phase3_Generative_AI_Prediction/results/metrics_per_horizon.csv", index=False)

        return metrics, y_true_unscaled, y_pred_unscaled
