"""
Phase 4 — Generative AI Future Scenario Generation (Conditional VAE)
====================================================================
Pipeline:
1. Load the Phase 3 engineered Twin dataset (the exact dataset the
   forecast models were trained on).
2. Load the Phase 3 TimeMixer predictors and produce the 12-step
   baseline forecast for the core targets.
3. Train a Conditional VAE on historical 12-step windows of the core
   network features, capturing their true joint distribution.
4. Sample the VAE latent space to generate correlated future
   trajectories, re-centered on the TimeMixer baseline forecast.
5. Cluster the samples into K representative scenarios (GMM + BIC),
   classify congestion with a RandomForest, attach XAI explanations,
   and export scenarios + the three required dashboard figures.
"""

import os
import sys
import pandas as pd
import numpy as np
import json

# ── Ensure all phases are on sys.path ────
_PHASE4_ROOT = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_PHASE4_ROOT, '..'))
_PHASE1_ROOT = os.path.abspath(os.path.join(_PROJECT_ROOT, 'phase1_Physical UAV-MEC Simulator'))
_PHASE2_ROOT = os.path.abspath(os.path.join(_PROJECT_ROOT, 'phase2_Digital_Twin'))
_PHASE3_ROOT = os.path.abspath(os.path.join(_PROJECT_ROOT, 'phase3_Generative_AI_Prediction'))

for p in [_PHASE1_ROOT, _PHASE2_ROOT, _PHASE3_ROOT, _PHASE4_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # type: ignore[import]

# Phase 2
import importlib.util
_phase2_spec = importlib.util.spec_from_file_location('phase2_main', os.path.join(_PHASE2_ROOT, 'main.py'))
_phase2_module = importlib.util.module_from_spec(_phase2_spec)  # type: ignore[arg-type]
_phase2_spec.loader.exec_module(_phase2_module)  # type: ignore[union-attr]
TwinSimulationEnvironment = _phase2_module.TwinSimulationEnvironment

# Phase 3
from preprocessing.data_preprocessing import DataPreprocessor
from model_archs.predictor import Predictor

# Phase 4
from scenario_generation.vae_generator import VAEScenarioEngine
from scenario_generation.scenario_builder import ScenarioBuilder
from scenario_generation.scenario_repository import ScenarioRepository
from scenario_generation.scenario_evaluator import ScenarioEvaluator
from scenario_generation.scenario_metrics import ScenarioMetrics
from scenario_generation.scenario_dashboard import generate_scenario_dashboard
from sklearn.ensemble import RandomForestClassifier

RESULTS_DIR = os.path.join(_PHASE4_ROOT, 'results')

# Core features the Generative Twin models jointly. The CVAE learns their
# correlated dynamics; the first three are also point-forecast by Phase 3.
TIMEMIXER_TARGETS = ["queue_length_uav0", "avg_delay", "task_demand"]
VAE_FEATURES = ["task_demand", "queue_length_uav0", "avg_delay",
                "avg_cpu_usage", "avg_bandwidth_usage"]

WINDOW_SIZE = 96
PRED_LEN = 12
NUM_VAE_SAMPLES = 300


def _derive_slot_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Derive network-wide slot-level CPU/bandwidth means from per-UAV columns."""
    slot_cpu = [c for c in df.columns if c.startswith("slot_cpu_uav")]
    slot_bw = [c for c in df.columns if c.startswith("slot_bandwidth_uav")]
    if slot_cpu and "avg_cpu_usage" not in df.columns:
        df["avg_cpu_usage"] = df[slot_cpu].mean(axis=1)
    if slot_bw and "avg_bandwidth_usage" not in df.columns:
        df["avg_bandwidth_usage"] = df[slot_bw].mean(axis=1)
    return df


def _load_timemixer_predictions(df: pd.DataFrame) -> dict:
    """Load the Phase 3 models and forecast the next PRED_LEN steps per target."""
    predicted_state = {}
    for target in TIMEMIXER_TARGETS:
        exp_dir = os.path.join(_PHASE3_ROOT, 'results', f'model_{target}')
        model_path = os.path.join(exp_dir, 'timemixer_model.pt')
        if not os.path.exists(model_path):
            print(f"  [!] Missing model for {target}. Run Phase 3 first.")
            continue

        # Refit with the SAME deterministic pipeline as Phase 3 training
        # (same dataset, same train_ratio) so features and scalers match
        # the checkpoint exactly.
        preprocessor = DataPreprocessor(
            window_size=WINDOW_SIZE, pred_len=PRED_LEN,
            target_columns=[target], predict_residual=True,
        )
        preprocessor.fit_transform(df.copy(), results_dir=exp_dir, train_ratio=0.7)

        predictor = Predictor(
            model_path=model_path,
            preprocessor=preprocessor,
            num_features=len(preprocessor.feature_columns),
            c_out=1,
            window_size=WINDOW_SIZE,
            pred_len=PRED_LEN,
            model_kwargs=dict(d_model=64, heads=4, layers=2, d_ff=128, dropout=0.2),
        )

        pred_dict = predictor.predict_next_state(df.copy())
        predicted_state[target] = pred_dict["_full_sequence"].flatten().tolist()
        if "congestion_level" in pred_dict:
            predicted_state["congestion_level"] = pred_dict["congestion_level"]
        print(f"    {target}: horizon mean = {np.mean(predicted_state[target]):.3f}")
    return predicted_state


def run_phase4():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=" * 60)
    print("  PHASE 4 — GENERATIVE SCENARIO CONSTRUCTION (CVAE)")
    print("=" * 60)

    config.SIMULATION_TIME = 15000
    num_users = 500

    # 1. Load the exact dataset used to train the Phase 3 models.
    cache_path = os.path.join(_PHASE3_ROOT, 'results',
                              f"_engineered_T{config.SIMULATION_TIME}_U{num_users}.pkl")
    if not os.path.exists(cache_path):
        print(f"  [!] Missing cached dataset at {cache_path}. Please run Phase 3 first.")
        return
    df = pd.read_pickle(cache_path)
    df = _derive_slot_aggregates(df)
    print(f"  Loaded Phase 3 engineered dataset: {df.shape[0]} rows, {df.shape[1]} features.")

    # 2. Spatial context for hotspot inference: instantiate the twin
    #    environment WITH its users/UAVs created (positions are seeded,
    #    no simulation loop needed).
    env = TwinSimulationEnvironment(num_users=num_users, seed=config.RANDOM_SEED)
    env.create_users()
    env.create_uavs()
    from simulator.association import associate_users_to_uavs  # type: ignore[import]
    associate_users_to_uavs(env.users, env.uavs)
    users = env.users

    # 3. Phase 3 baseline forecasts.
    print("\n  [Phase 3] Generating TimeMixer baseline forecasts...")
    predicted_state = _load_timemixer_predictions(df)

    # 4. Train the Conditional VAE on the historical joint dynamics.
    print("\n  [Phase 4] Training Conditional VAE on Twin history...")
    vae = VAEScenarioEngine(feature_names=VAE_FEATURES, horizon=PRED_LEN,
                            latent_dim=16, beta=0.5, seed=config.RANDOM_SEED)
    vae_history = vae.fit(df, epochs=60, batch_size=128)

    # 5. Generate correlated future trajectories conditioned on the
    #    current network state.
    current_state = {f: float(df.iloc[-1][f]) for f in VAE_FEATURES}
    trajectories = vae.generate(current_state, num_samples=NUM_VAE_SAMPLES)

    # Re-center the ensemble on the TimeMixer point forecast for the targets
    # Phase 3 predicts: the forecaster provides the trajectory, the VAE
    # provides physically realistic correlated variability around it.
    for i, feat in enumerate(VAE_FEATURES):
        if feat in predicted_state and isinstance(predicted_state[feat], list):
            baseline = np.array(predicted_state[feat])
            ensemble_mean = trajectories[:, :, i].mean(axis=0)
            trajectories[:, :, i] += (baseline - ensemble_mean)[None, :]
            if "cpu" in feat or "bandwidth" in feat:
                trajectories[:, :, i] = np.clip(trajectories[:, :, i], 0.0, 1.0)
            else:
                trajectories[:, :, i] = np.maximum(trajectories[:, :, i], 0.0)

    samples = vae.to_sample_dicts(trajectories)
    # Fill VAE-only features into the predicted state (for export/reference).
    for i, feat in enumerate(VAE_FEATURES):
        if feat not in predicted_state:
            predicted_state[feat] = trajectories[:, :, i].mean(axis=0).tolist()
    predicted_state["network_load"] = predicted_state["avg_bandwidth_usage"]
    for s in samples:
        s["network_load"] = list(s["avg_bandwidth_usage"])

    print(f"  Generated {len(samples)} VAE trajectories "
          f"({PRED_LEN} steps x {len(VAE_FEATURES)} features).")

    # 6. AI congestion classifier (ground truth from historical queue quantiles).
    print("\n  [Phase 4] Training AI Congestion Classifier...")
    q75 = df["queue_length_uav0"].quantile(0.75)
    q90 = df["queue_length_uav0"].quantile(0.90)
    y_clf = df["queue_length_uav0"].apply(lambda q: 2 if q > q90 else (1 if q > q75 else 0))
    X_clf_features = ["task_demand", "queue_length_uav0", "avg_delay", "avg_cpu_usage"]
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(df[X_clf_features], y_clf)

    # 7. Cluster samples into K representative scenarios (GMM + BIC).
    print("\n  [Phase 4] Clustering VAE samples into scenarios (GMM)...")
    builder = ScenarioBuilder(area_x=config.AREA_X, area_y=config.AREA_Y,
                              num_scenarios_range=(3, 6),
                              classifier=clf, clf_features=X_clf_features)
    scenarios = builder.build_scenarios(samples, predicted_state, users)

    print(f"\n  Generated {len(scenarios)} Scenarios:")
    for sc in scenarios:
        print(f"    - {sc.label}: Demand={sc.task_demand[-1]:.0f}, "
              f"CPU={sc.cpu_usage[-1]*100:.1f}%, Congestion={sc.congestion_level}, "
              f"Prob={sc.probability*100:.1f}%")
        print(f"      Reasons: {', '.join(sc.explanation)}")
        if sc.recommendations:
            print(f"      Action:  {sc.recommendations[0]}")

    # 8. Risk evaluation and scenario-set metrics.
    print("\n  [Phase 4] Evaluating Scenario Risks...")
    evaluator = ScenarioEvaluator()
    evals = evaluator.evaluate(scenarios, predicted_state)
    for e in evals:
        print(f"    {e['label']} -> Severity: {e['severity']} "
              f"(Demand: {e['demand_risk']}, Congestion: {e['congestion_risk']})")

    metrics = ScenarioMetrics.compute_metrics(scenarios)
    print("\n  [Phase 4] Scenario Set Metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    # 9. Persist scenarios + metrics.
    scenario_repo = ScenarioRepository()
    scenario_repo.add_scenarios(config.SIMULATION_TIME, scenarios)

    json_path = os.path.join(RESULTS_DIR, "future_scenarios.json")
    scenario_repo.export_latest_json(json_path)
    print(f"\n  Scenarios exported to: {json_path}")

    csv_path = os.path.join(RESULTS_DIR, "scenario_summary.csv")
    csv_data = []
    for sc in scenarios:
        row = sc.to_dict()
        row["hotspot_x"] = row["hotspot_location"][0]
        row["hotspot_y"] = row["hotspot_location"][1]
        del row["hotspot_location"]
        del row["service_popularity"]  # Complex object
        csv_data.append(row)
    pd.DataFrame(csv_data).to_csv(csv_path, index=False)
    print(f"  Summary exported to: {csv_path}")

    metrics_path = os.path.join(RESULTS_DIR, "scenario_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"  Metrics exported to: {metrics_path}")

    vae_loss_path = os.path.join(RESULTS_DIR, "vae_training_history.csv")
    pd.DataFrame(vae_history).to_csv(vae_loss_path, index=False)
    print(f"  VAE training history exported to: {vae_loss_path}")

    # 10. Dashboard — only the three required figures (stale ones removed).
    dashboard_dir = os.path.join(RESULTS_DIR, "dashboard")
    generate_scenario_dashboard(scenarios, dashboard_dir,
                                vae_history=vae_history, history_df=df)
    print(f"  Dashboard figures saved to: {dashboard_dir}")

    print(f"\n{'=' * 60}")
    print(f"  PHASE 4 COMPLETE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    run_phase4()
