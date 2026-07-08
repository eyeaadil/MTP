"""
Data Preprocessing
==================
Cleans data, applies scaling (fit on the TRAIN split only), and generates the
sliding-window dataset (X, Y) required for Forecast Model training.

Phase 3 performance fixes baked in here:
  1. Residual / anchor targets (``predict_residual=True``): the model learns
     ``y[t+h] - y[t_last]`` instead of the absolute value. This makes the highly
     autocorrelated, drifting targets (queue_length, throughput) stationary, so
     the trivial "repeat last value" solution sits near the origin and the model
     only has to learn the *deviation* from persistence. Reconstruction adds the
     per-window anchor back.
  2. No leakage: scalers and the constant/correlated column selection are fit on
     the training rows only, then applied to the whole series. Previously they
     were fit on train+val+test.
  3. Feature pruning: the ~900 per-service ``service_Service_*`` columns are
     dropped — they are mostly constant/noise and swamp the informative signal.

Sliding window:
    X shape: (samples, window_size, features)
    Y shape: (samples, pred_len, c_out)   # residual targets when enabled
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
import torch
from typing import Tuple
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os


class DataPreprocessor:
    """Prepares data for the PyTorch Forecast Model."""

    def __init__(
        self,
        window_size: int = 48,
        pred_len: int = 12,
        scaler_type: str = "StandardScaler",
        target_columns: list = None,
        predict_residual: bool = True,
        corr_threshold: float = 0.98,
        drop_service_detail: bool = True,
    ):
        self.window_size = window_size
        self.pred_len = pred_len
        self.scaler_type = scaler_type
        self.target_columns = target_columns
        self.predict_residual = predict_residual
        self.corr_threshold = corr_threshold
        self.drop_service_detail = drop_service_detail

        if scaler_type == "MinMaxScaler":
            self.scaler_x = MinMaxScaler()
            self.scaler_y = MinMaxScaler()
        elif scaler_type == "RobustScaler":
            self.scaler_x = RobustScaler()
            self.scaler_y = RobustScaler()
        else:
            self.scaler_x = StandardScaler()
            self.scaler_y = StandardScaler()

        self.feature_columns = None
        self.output_columns = None
        self.output_indices = None  # positions of output_columns within feature_columns
        self.removed_features = []  # List of dicts with keys 'feature' and 'reason'
        self.target_features_count = 12  # Target number of features to keep

    def _check_data_quality(self, df: pd.DataFrame, output_dir: str):
        """Perform data quality checks, print summary, and save to JSON."""
        print(f"\n{'='*40}")
        print("  DATA QUALITY REPORT")
        print(f"{'='*40}")

        report = {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": int(df.isna().sum().sum()),
            "duplicates": int(df.duplicated().sum()),
            "constant_features": [col for col in df.columns if df[col].nunique() <= 1],
            "infinite_values": int(np.isinf(df.select_dtypes(include=[np.number])).sum().sum()),
        }

        print(f"  Rows:              {report['rows']}")
        print(f"  Columns:           {report['columns']}")
        print(f"  Missing Values:    {report['missing_values']}")
        print(f"  Duplicates:        {report['duplicates']}")
        print(f"  Infinite Values:   {report['infinite_values']}")
        print(f"  Constant Features: {len(report['constant_features'])}")
        if report['constant_features']:
            print(f"    -> {report['constant_features'][:5]} ...")

        print(f"{'='*40}\n")

        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "data_quality_report.json"), "w") as f:
            json.dump(report, f, indent=4)

    def _generate_dataset_statistics(self, df: pd.DataFrame, output_dir: str):
        """Generate and save dataset statistics."""
        stats_df = df.describe().T
        stats_df['variance'] = df.var()
        stats_df = stats_df[['mean', 'std', 'min', 'max', 'variance']]

        os.makedirs(output_dir, exist_ok=True)
        stats_df.to_csv(os.path.join(output_dir, "dataset_statistics.csv"), index=True, index_label="Feature")

    def _generate_correlation_report(self, df: pd.DataFrame, output_dir: str):
        """Generate correlation matrix and save plot (does not drop features)."""
        corr = df.corr()

        high_corr = []
        for i in range(len(corr.columns)):
            for j in range(i):
                if abs(corr.iloc[i, j]) > 0.95:
                    high_corr.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))
        print(f"  Correlation Report: {len(high_corr)} pairs with |corr| > 0.95.")

        plt.figure(figsize=(20, 16))
        sns.heatmap(corr, cmap="coolwarm", center=0, xticklabels=False, yticklabels=False)
        plt.title("Feature Correlation Matrix")
        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, "feature_correlation.png"), dpi=300)
        plt.close()

    def _drop_correlated_features(self, df: pd.DataFrame, fit_df: pd.DataFrame) -> pd.DataFrame:
        """Drop one feature from near-duplicate pairs (correlation from TRAIN only)."""
        corr = fit_df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop_cols = [c for c in upper.columns if any(upper[c] > self.corr_threshold)]

        # Never drop the forecast targets.
        if self.target_columns:
            drop_cols = [c for c in drop_cols if c not in self.target_columns]

        if drop_cols:
            print(f"  Dropping {len(drop_cols)} near-duplicate features (|corr| > {self.corr_threshold}).")
            for c in drop_cols:
                self.removed_features.append({"feature": c, "reason": "High Correlation"})
            df = df.drop(columns=drop_cols)
        return df

    def fit_transform(
        self,
        df: pd.DataFrame,
        results_dir: str = "phase3_Generative_AI_Prediction/results",
        train_ratio: float = 0.7,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Clean features and scale. Scalers and column-selection are fit on the
        first ``train_ratio`` fraction of rows only to avoid leakage.
        """
        # 0. Drop per-service detail columns (mostly constant/noise, huge count).
        if self.drop_service_detail:
            svc_cols = [c for c in df.columns if c.startswith("service_Service_")]
            if svc_cols:
                print(f"  Pruning {len(svc_cols)} per-service detail columns.")
                for c in svc_cols:
                    self.removed_features.append({"feature": c, "reason": "Service-specific explosion"})
                df = df.drop(columns=svc_cols)

        n_train = max(1, int(len(df) * train_ratio))
        fit_slice = df.iloc[:n_train]

        # 1. Drop features that are constant on the TRAIN split.
        constant_cols = [c for c in df.columns if fit_slice[c].nunique() <= 1]
        constant_cols = [c for c in constant_cols if not (self.target_columns and c in self.target_columns)]
        if constant_cols:
            for c in constant_cols:
                self.removed_features.append({"feature": c, "reason": "Constant/Zero Variance"})
            df = df.drop(columns=constant_cols)
            
        self._check_data_quality(df, results_dir)

        # 2. Drop near-duplicate features (correlation measured on TRAIN split).
        df = self._drop_correlated_features(df, df.iloc[:n_train])
        
        # 3. Correlation-based feature selection if we have too many features
        if len(df.columns) > self.target_features_count and self.target_columns:
            print(f"  Selecting top {self.target_features_count} features based on correlation with {self.target_columns[0]}...")
            
            # Use the first target for correlation ranking
            target_col = self.target_columns[0]
            corr_with_target = df.iloc[:n_train].corr()[target_col].abs()
            
            # Sort by correlation, descending. Keep target cols and top N others
            sorted_cols = corr_with_target.sort_values(ascending=False).index.tolist()
            
            # Always keep targets
            keep_cols = [c for c in self.target_columns if c in df.columns]
            
            # Fill the rest with the highest correlated features
            for col in sorted_cols:
                if len(keep_cols) >= self.target_features_count:
                    break
                if col not in keep_cols:
                    keep_cols.append(col)
                    
            # Record dropped features
            dropped_for_count = [c for c in df.columns if c not in keep_cols]
            for c in dropped_for_count:
                self.removed_features.append({"feature": c, "reason": "Low Target Correlation (Feature Limit)"})
                
            df = df[keep_cols]

        # 3. Save feature report
        if self.removed_features:
            pd.DataFrame(self.removed_features).to_csv(os.path.join(results_dir, "feature_report.csv"), index=False)


        self._generate_dataset_statistics(df, results_dir)
        self._generate_correlation_report(df, results_dir)

        df = df.ffill().fillna(0.0)
        self.feature_columns = df.columns.tolist()

        # Output (target) columns.
        if self.target_columns:
            self.output_columns = [c for c in self.target_columns if c in df.columns]
        else:
            self.output_columns = self.feature_columns
        self.output_indices = [self.feature_columns.index(c) for c in self.output_columns]

        # Fit scalers on TRAIN rows only, transform the whole series.
        fit_slice = df.iloc[:n_train]
        self.scaler_x.fit(fit_slice)
        self.scaler_y.fit(fit_slice[self.output_columns])

        scaled_x = self.scaler_x.transform(df)
        scaled_y = self.scaler_y.transform(df[self.output_columns])

        return scaled_x, scaled_y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using the fitted scaler (returns scaled X)."""
        df = df.ffill().fillna(0.0)
        df_x = df[self.feature_columns]
        return self.scaler_x.transform(df_x)

    def inverse_transform_y(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform scaled (absolute) Y data back to original scale."""
        if len(data.shape) == 3:
            B, L, F = data.shape
            inv_data = self.scaler_y.inverse_transform(data.reshape(-1, F))
            return inv_data.reshape(B, L, F)
        return self.scaler_y.inverse_transform(data)

    def create_sliding_windows(
        self, data_x: np.ndarray, data_y: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create the sliding-window dataset.

        Args:
            data_x: Scaled array (time_steps, features).
            data_y: Scaled array (time_steps, c_out).

        Returns:
            X: (samples, window_size, features)
            Y: (samples, pred_len, c_out). Residual targets (future minus the
               value at the last input step) when ``predict_residual`` is set.
        """
        X, Y = [], []
        for i in range(len(data_x) - self.window_size - self.pred_len + 1):
            x_win = data_x[i: i + self.window_size]
            y_fut = data_y[i + self.window_size: i + self.window_size + self.pred_len]
            if self.predict_residual:
                anchor = data_y[i + self.window_size - 1]  # last observed target (scaled)
                y_fut = y_fut - anchor
            X.append(x_win)
            Y.append(y_fut)

        return (
            torch.tensor(np.array(X), dtype=torch.float32),
            torch.tensor(np.array(Y), dtype=torch.float32),
        )

    def reconstruct_absolute(self, y_resid: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        """
        Rebuild absolute (still-scaled) targets from residual predictions.

        Args:
            y_resid: (B, pred_len, c_out) residual predictions in scaled space.
            anchor:  (B, c_out) last observed scaled target values.
        """
        if not self.predict_residual:
            return y_resid
        return y_resid + anchor[:, None, :]

    def train_val_test_split(
        self, X: torch.Tensor, Y: torch.Tensor, train_ratio: float = 0.7, val_ratio: float = 0.15
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split the dataset chronologically into train, validation and test."""
        total_samples = len(X)
        train_end = int(total_samples * train_ratio)
        val_end = train_end + int(total_samples * val_ratio)

        X_train, Y_train = X[:train_end], Y[:train_end]
        X_val, Y_val = X[train_end:val_end], Y[train_end:val_end]
        X_test, Y_test = X[val_end:], Y[val_end:]

        return X_train, Y_train, X_val, Y_val, X_test, Y_test
