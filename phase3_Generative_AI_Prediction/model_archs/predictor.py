"""
Predictor
=========
Uses the trained Informer model to forecast the next network-state targets and
infer a congestion level for Twin integration (Phases 4-9).

Rebuilt to match the training pipeline:
  - passes ``c_out`` and the same architecture hyper-parameters as training so
    ``load_state_dict`` succeeds,
  - reconstructs absolute values from residual (anchor) predictions,
  - maps predictions onto the model's actual output (target) columns.
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict

from model_archs.timemixer import TimeMixerModel  # type: ignore[import]
from preprocessing.data_preprocessing import DataPreprocessor  # type: ignore[import]


class Predictor:
    """Predicts future Digital Twin target metrics using TimeMixer."""

    def __init__(
        self,
        model_path: str,
        preprocessor: DataPreprocessor,
        num_features: int,
        c_out: int,
        window_size: int = 96,
        label_len: int = 24,
        pred_len: int = 12,
        model_kwargs: dict = None,
    ):
        self.preprocessor = preprocessor
        self.window_size = window_size
        self.label_len = label_len
        self.pred_len = pred_len
        self.feature_columns = preprocessor.feature_columns
        self.output_columns = preprocessor.output_columns

        model_kwargs = model_kwargs or {}
        self.model = TimeMixerModel(
            num_features=num_features,
            c_out=c_out,
            seq_len=window_size,
            pred_len=pred_len,
            **model_kwargs,
        )
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()

    def predict_next_state(self, recent_history_df: pd.DataFrame, uav_cpu_capacity: float = 3.0e9) -> Dict:
        """
        Forecast the next ``pred_len`` steps given recent history.

        Args:
            recent_history_df: DataFrame with at least ``window_size`` recent states.

        Returns:
            Dict of predicted target values (averaged over the horizon), plus the
            full per-step sequence and an inferred congestion level.
        """
        if len(recent_history_df) < self.window_size:
            raise ValueError(f"Need at least {self.window_size} past states for prediction.")

        recent_data = recent_history_df.iloc[-self.window_size:]
        scaled_data = self.preprocessor.transform(recent_data)  # (W, F)

        X_tensor = torch.tensor(scaled_data, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            mean_tensor, var_tensor = self.model(X_tensor)

        pred_scaled = mean_tensor.numpy()
        var_scaled = var_tensor.numpy()

        # Reconstruct absolute (scaled) values from residual predictions.
        anchor = scaled_data[-1, self.preprocessor.output_indices][None, :]  # (1, c_out)
        pred_abs_scaled = self.preprocessor.reconstruct_absolute(pred_scaled, anchor)

        pred_unscaled = self.preprocessor.inverse_transform_y(pred_abs_scaled)[0]  # (pred_len, c_out)
        
        # Take the MAXIMUM value predicted in the horizon to ensure 
        # the system reacts proactively to the worst-case incoming spike.
        worst_case_pred = np.max(pred_unscaled, axis=0)

        pred_dict = {}
        for idx, col in enumerate(self.output_columns):
            pred_dict[col] = max(0.0, float(worst_case_pred[idx]))
            
        pred_dict["_full_sequence"] = pred_unscaled
        pred_dict["_variance_sequence"] = var_scaled[0]  # Store raw variance scaled
        pred_dict["congestion_level"] = self._infer_congestion(pred_dict, uav_cpu_capacity)
        return pred_dict

    def _infer_congestion(self, pred: dict, uav_cpu_capacity: float) -> str:
        """Infer network congestion dynamically using uav_cpu_capacity."""
        queue = pred.get("queue_length_uav0", 0.0)
        demand = pred.get("task_demand", 0.0)

        # Map 3.0e9 CPU capacity to an effective queue buffer limit (e.g., 60 tasks)
        effective_capacity = (uav_cpu_capacity / 3.0e9) * 60.0
        
        queue_ratio = queue / max(1.0, effective_capacity)
        demand_ratio = demand / max(1.0, effective_capacity * 0.75)

        if queue_ratio > 0.8 or demand_ratio > 0.8:
            return "High"
        elif queue_ratio > 0.4 or demand_ratio > 0.4:
            return "Medium"
        return "Low"
