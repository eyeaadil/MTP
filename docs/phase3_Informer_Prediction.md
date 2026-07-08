# Phase 3: Deep Time-Series Forecasting (TimeMixer Prediction)

## Overview
Phase 3 introduces the first layer of proactive intelligence. Instead of reacting to current network conditions, this phase utilizes a Deep Learning forecaster (a lightweight **TimeMixer** architecture) to predict *future* network states based on the historical trends stored in the Digital Twin. The forecasts drive every downstream decision phase (caching, migration, deployment, scheduling, allocation).

## What is Implemented
1. **Dataset Builder (`preprocessing/dataset_builder.py`):** Extracts the full flat time-series of Digital Twin snapshots (per-UAV CPU/queue/energy/battery, task demand, delays, hotspot analytics) and aggregates the ~900 sparse per-service columns into compact statistics (total requests, active-service count, top-5 ratio, service entropy).
2. **Feature Engineering (`preprocessing/feature_engineering.py`):** Physically-motivated features — rolling/EMA statistics, lag features, daily-cycle harmonics matching the Phase 1 NHPP generator (period 240), event-cycle phase (period 1000), network-wide aggregates (net queue flow = arrivals − departures, congestion ratios, distance interactions).
3. **Leakage-Free Preprocessing (`preprocessing/data_preprocessing.py`):**
   - Scalers and feature selection are fit on the **training split only** (first 70% of the series), then applied to the whole series.
   - Constant and near-duplicate (|corr| > 0.98) features are dropped; the feature set is capped at the top 80 columns ranked by train-split correlation with the target.
   - **Residual (anchor) targets:** the model learns `y[t+h] − y[t_last]` instead of the absolute value, making drifting targets stationary; the per-window anchor is added back at reconstruction.
4. **TimeMixer Network (`model_archs/timemixer.py`):** A PyTorch multi-scale mixing model (alternating time-mixing and feature-mixing MLP blocks with residual connections and LayerNorm), optimized for fast CPU inference. One model is trained **per target**: `queue_length_uav0`, `avg_delay`, and `task_demand`.
5. **Training Pipeline (`training/trainer.py`):** AdamW + Huber loss, cosine-annealing schedule with linear warmup, gradient clipping, early stopping, and best-checkpoint saving.
6. **Evaluation (`training/evaluator.py`):** Reports MAE / RMSE / SMAPE / R² per target and per horizon step, and — critically — a **naive persistence baseline** (repeat last value). A model is only accepted if it beats persistence (positive skill score).

## How it Works
1. The Digital Twin repository (15,000 slots, 500 users) is serialized into an engineered feature dataset.
2. A sliding window of the past **96 time steps** is fed to the TimeMixer, which predicts the next **12 time steps** for each target.
3. Because targets are residuals, the trivial "repeat last value" solution sits at the origin — the network only has to learn *deviations* from persistence (surges, drains, congestion onsets).
4. The `Predictor` class reconstructs absolute forecasts, averages them over the horizon, and infers a congestion level (Low / Medium / High) that is written back into the Twin's `future_state` for Phases 4–9.

## Expected Output in Graphs
*   **Prediction-vs-Truth Dashboards (per target):** Test-set trajectories with forecast overlays, training/validation loss curves, and error distributions.
*   **Skill-vs-Persistence Table (`experiment_summary.csv`):** Model RMSE vs Naive RMSE and skill score per target — the acceptance bar proving the forecaster adds real predictive value over a statistical baseline.
*   **Per-Horizon Metrics (`metrics_per_horizon.csv`):** Shows how accuracy degrades gracefully from step 1 to step 12.
