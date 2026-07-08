"""
Phase 3 — Generative AI Prediction (Target-Wise Models)
=======================================================
Trains individual TimeMixer models for Queue Length, Average Delay, and Task Demand.
"""

import os
import sys
import pandas as pd
import torch
import json

# ── Ensure Phase 1, Phase 2, and Phase 3 are on sys.path ────
_PHASE3_ROOT = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_PHASE3_ROOT, '..'))
_PHASE2_ROOT = os.path.abspath(os.path.join(_PROJECT_ROOT, 'phase2_Digital_Twin'))
_PHASE1_ROOT = os.path.abspath(os.path.join(_PROJECT_ROOT, 'phase1_Physical UAV-MEC Simulator'))

for p in [_PHASE1_ROOT, _PHASE2_ROOT, _PHASE3_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Import Phase 1+2
import config  # type: ignore[import]
import importlib.util
_phase2_spec = importlib.util.spec_from_file_location('phase2_main', os.path.join(_PHASE2_ROOT, 'main.py'))
_phase2_module = importlib.util.module_from_spec(_phase2_spec)
_phase2_spec.loader.exec_module(_phase2_module)  # type: ignore[union-attr]
TwinSimulationEnvironment = _phase2_module.TwinSimulationEnvironment

# Import Phase 3 Prediction Modules
import sys; print(sys.path); from preprocessing.dataset_builder import build_dataset  # type: ignore[import]
from preprocessing.data_preprocessing import DataPreprocessor
from preprocessing.feature_engineering import FeatureEngineer
from model_archs.timemixer import TimeMixerModel  # type: ignore[import]
from training.trainer import ModelTrainer  # type: ignore[import]
from training.evaluator import ModelEvaluator  # type: ignore[import]
from model_archs.predictor import Predictor  # type: ignore[import]
from dashboard.dashboard import generate_prediction_dashboard  # type: ignore[import]

RESULTS_DIR = os.path.join(_PHASE3_ROOT, 'results')


def run_phase3():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 60)
    print("  PHASE 3 — TARGET-WISE PREDICTION (TIMEMIXER)")
    print("=" * 60)

    # Tunable knobs (env overrides so hyper-parameter sweeps don't edit code).
    config.SIMULATION_TIME = int(os.environ.get("PHASE3_SIM_TIME", "1000"))
    num_users = int(os.environ.get("PHASE3_NUM_USERS", "500"))
    learning_rate = float(os.environ.get("PHASE3_LR", "5e-4"))
    force_rebuild = False # Force rebuild to reflect new preprocessing

    # Base columns to engineer from
    base_columns = [
        "queue_length_uav0",
        "avg_delay",
        "task_demand"
    ]
    
    # Targets (throughput is handled via naive persistence baseline)
    all_targets = [
        "queue_length_uav0_ema_10",
        "avg_delay_ema_10",
        "task_demand_ema_10"
    ]

    # 1-2. Build the engineered dataset — cached, because the twin simulation is
    # deterministic (seed) and dominates runtime (~10 min). Hyper-parameter
    # sweeps reuse the cache and only re-train (~2 min).
    cache_path = os.path.join(RESULTS_DIR, f"_engineered_T{config.SIMULATION_TIME}_U{num_users}.pkl")
    repo = None
    if os.path.exists(cache_path) and not force_rebuild:
        df = pd.read_pickle(cache_path)
        print(f"  Loaded cached engineered dataset: {df.shape[0]} rows, {df.shape[1]} features.")
        print(f"    (set PHASE3_FORCE_REBUILD=1 to regenerate from the simulation)")
    else:
        env = TwinSimulationEnvironment(num_users=num_users, seed=config.RANDOM_SEED)
        env.run()
        repo = env.state_repository
        print(f"\n  Collected {repo.get_size()} Twin states for training.")

        df = build_dataset(repo.get_all_states())
        print(f"  Dataset built: {df.shape[0]} rows, {df.shape[1]} features.")

        engineer = FeatureEngineer(base_columns=base_columns)
        df = engineer.transform(df)
        print(f"  Feature engineering applied. New shape: {df.shape}")

        df.to_pickle(cache_path)
        print(f"  Cached engineered dataset -> {os.path.basename(cache_path)}")

    window_size = 96
    pred_len = 12
    
    target_results = {}
    predictors = {}

    for target in all_targets:
        print(f"\n{'=' * 60}")
        print(f"  TRAINING MODEL FOR TARGET: {target}")
        print(f"{'=' * 60}")
        
        exp_dir = os.path.join(RESULTS_DIR, f'model_{target}')
        os.makedirs(exp_dir, exist_ok=True)
        
        # Preprocess for single target
        preprocessor = DataPreprocessor(
            window_size=window_size,
            pred_len=pred_len,
            scaler_type="RobustScaler",
            target_columns=[target],
            predict_residual=False,
        )
        scaled_x, scaled_y = preprocessor.fit_transform(df, results_dir=exp_dir, train_ratio=0.7)
        
        X, Y = preprocessor.create_sliding_windows(scaled_x, scaled_y)
        X_train, Y_train, X_val, Y_val, X_test, Y_test = preprocessor.train_val_test_split(X, Y)
        print(f"  Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        # Initialize TimeMixer
        num_features = X.shape[2]
        c_out = Y.shape[2]
        model_kwargs = dict(
            d_model=64,
            heads=4,
            layers=2,
            d_ff=128,
            dropout=0.4,
        )
        model = TimeMixerModel(
            num_features=num_features,
            c_out=c_out,
            seq_len=window_size,
            pred_len=pred_len,
            **model_kwargs,
        )
        
        trainer = ModelTrainer(model=model, learning_rate=learning_rate, epochs=50)
        
        model_save_path = os.path.join(exp_dir, 'timemixer_model.pt')
        train_losses, val_losses = trainer.train(
            X_train, Y_train, X_val, Y_val, 
            epochs=50, batch_size=32, patience=7,
            save_path=model_save_path
        )
        
        # Evaluate Model
        print(f"\n  Evaluating {target} model...")
        model.load_state_dict(torch.load(model_save_path, weights_only=True))
        
        evaluator = ModelEvaluator(model=model, preprocessor=preprocessor)
        metrics, y_true_unscaled, y_pred_unscaled = evaluator.evaluate(X_test, Y_test)
        
        # Unscale X_test for the dashboard
        x_test_np = X_test.numpy()
        out_indices = [preprocessor.feature_columns.index(target)]
        x_test_np_subset = x_test_np[:, :, out_indices]
        B_x, L_x, F_x = x_test_np_subset.shape
        x_test_unscaled = preprocessor.inverse_transform_y(x_test_np_subset).reshape(B_x, L_x, F_x)
        
        # Generate Dashboard
        dashboard_dir = os.path.join(exp_dir, 'dashboard')
        generate_prediction_dashboard(
            x_test_unscaled,
            y_true_unscaled, 
            y_pred_unscaled, 
            [target], 
            dashboard_dir,
            train_losses,
            val_losses
        )
        
        # Save metrics and predictions
        with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4)
        pd.DataFrame([metrics]).to_csv(os.path.join(exp_dir, "metrics.csv"), index=False)
        
        pred_flat = y_pred_unscaled.reshape(-1, y_pred_unscaled.shape[-1])
        pd.DataFrame(pred_flat, columns=preprocessor.output_columns).to_csv(os.path.join(exp_dir, "predictions.csv"), index=False)
        
        target_results[target] = metrics
        
        # Keep predictor for final integration
        predictors[target] = Predictor(
            model_path=model_save_path,
            preprocessor=preprocessor,
            num_features=num_features,
            c_out=c_out,
            window_size=window_size,
            pred_len=pred_len,
            model_kwargs=model_kwargs,
        )

    print(f"\n{'=' * 60}")
    print("  TARGET-WISE EXPERIMENT SUMMARY")
    print(f"{'=' * 60}")
    
    summary_records = []
    for tgt, met in target_results.items():
        summary_records.append({
            "Target": tgt,
            "Model RMSE": met.get(f"{tgt}_rmse", 0.0),
            "Naive RMSE": met.get(f"{tgt}_naive_rmse", 0.0),
            "Skill vs Naive": met.get(f"{tgt}_skill_vs_naive", 0.0),
            "R2": met.get(f"{tgt}_r2", 0.0)
        })
        
    summary_df = pd.DataFrame(summary_records)
    print(summary_df.to_markdown(index=False))
    summary_df.to_csv(os.path.join(RESULTS_DIR, "experiment_summary.csv"), index=False)
    
    # 8. Twin Integration Demonstration (only when the live twin repo exists;
    #    skipped on cached runs, which have no simulation state to attach to).
    print(f"\n  Demonstrating Twin Integration...")
    future_state_dict = {}
    for tgt, predictor in predictors.items():
        pred_dict = predictor.predict_next_state(df)
        future_state_dict[tgt] = pred_dict[tgt]
        if "congestion_level" in pred_dict:
            future_state_dict["congestion_level"] = pred_dict["congestion_level"]

    if repo is not None:
        latest_state = repo.get_latest_state()
        latest_state.future_state = future_state_dict
        print(f"  Twin Integration Successful. Twin's future_state:")
    else:
        print(f"  (cached run — twin repo not loaded; showing predicted future_state)")
    for k, v in future_state_dict.items():
        if isinstance(v, float) or isinstance(v, int):
            print(f"    {k}: {v:.4f}")
        else:
            print(f"    {k}: {v}")

    print(f"\n{'=' * 60}")
    print(f"  PHASE 3 COMPLETE")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    run_phase3()
