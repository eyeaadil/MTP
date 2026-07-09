"""
Phase 7 — Predictive UAV Deployment (HKPSO)
===========================================
Evaluates deployment strategies (Fixed, Random, Reactive, Predictive) on an
identical seeded flash-crowd workload driven by the Phase 4 scenario
forecasts. The Predictive method plans with HKPSO on the scenario mixture
BEFORE the crowd forms; Reactive can only optimize what it observes.
"""

import os
import sys
import json
import pandas as pd
from typing import List

# Path hacks to import from previous phases
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
sys.path.insert(0, os.path.join(parent_dir, 'phase1_Physical UAV-MEC Simulator'))
sys.path.insert(0, os.path.join(parent_dir, 'phase2_Digital_Twin'))

from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario
from deployment.deployment_baselines import DeploymentSimulationWrapper
from deployment.deployment_dashboard import DeploymentDashboard


def load_scenarios() -> List[Scenario]:
    scenario_file = os.path.join(parent_dir, 'phase4_Scenario_Generation',
                                 'results', 'future_scenarios.json')
    if not os.path.exists(scenario_file):
        print(f"ERROR: Scenarios not found at {scenario_file}. Run Phase 4 first.")
        return []

    scenarios = []
    with open(scenario_file, 'r') as f:
        data = json.load(f)
        for s in data:
            scenarios.append(Scenario(
                scenario_id=s['scenario_id'],
                probability=s['probability'],
                task_demand=s.get('task_demand', []),
                service_popularity=s.get('service_popularity', {}),
                cpu_usage=s.get('cpu_usage', []),
                bandwidth_usage=s.get('bandwidth_usage', []),
                queue_length=s.get('queue_length', []),
                avg_delay=s.get('avg_delay', []),
                uav_load=s.get('uav_load', []),
                congestion_level=s.get('congestion_level', 'Low'),
                hotspot_location=tuple(s.get('hotspot_location', (0.0, 0.0))),
                label=s.get('label', 'Normal'),
                explanation=s.get('explanation', []),
                recommendations=s.get('recommendations', []),
            ))
    return scenarios


def run_phase7():
    print("=" * 60)
    print("  PHASE 7 — PREDICTIVE UAV DEPLOYMENT (HKPSO)")
    print("=" * 60)

    scenarios = load_scenarios()
    if not scenarios:
        return

    print(f"  Loaded {len(scenarios)} future scenarios from the Digital Twin.")
    best = max(scenarios, key=lambda s: s.probability)
    print(f"  Most probable scenario: {best.label} ({best.probability*100:.1f}%) "
          f"-> hotspot at ({best.hotspot_location[0]:.0f}, {best.hotspot_location[1]:.0f})")
    print("\n  Starting Evaluation Experiment...\n")

    user_counts = [100, 200, 300, 400, 500]
    methods = ["Fixed", "Random", "Reactive", "Predictive"]
    seeds = [42, 43, 44]   # results are averaged across independent runs

    results = []
    coverage_histories = {}     # method -> per-slot coverage (500-user runs)
    map_data = {}

    import config  # available via the path hacks above
    import numpy as np

    mean_keys = ["CoverageRatio", "AvgDelay", "ServedDelay", "SuccessRate",
                 "Throughput", "EnergyConsumed", "DistanceFlown", "UncoveredTasks", "NumRelocations"]

    for users in user_counts:
        print(f"  Testing with {users} users (averaged over {len(seeds)} seeds):")
        for method in methods:
            runs = []
            for seed in seeds:
                sim = DeploymentSimulationWrapper(num_users=users, method=method,
                                                  scenarios=scenarios, seed=seed)
                runs.append((sim, sim.run()))

            summary = {"Method": method, "Users": users}
            for key in mean_keys:
                summary[key] = float(np.mean([r[key] for _, r in runs]))

            if users == 500:
                histories = np.array([r["CoverageHistory"] for _, r in runs])
                coverage_histories[method] = histories.mean(axis=0).tolist()
                if method == "Predictive":
                    sim0, run0 = runs[0]  # seed 42 for the illustrative map
                    map_data = {
                        "before": sim0.initial_uav_coords,
                        "after": run0["FinalCoords"],
                        "users": run0["FinalUserCoords"],
                        "event": sim0.event_xy,
                    }

            results.append(summary)
            print(f"    {method:11}... Done. (Coverage: {summary['CoverageRatio']*100:5.1f}%, "
                  f"Delay: {summary['AvgDelay']:.3f}s, Success: {summary['SuccessRate']*100:5.1f}%, "
                  f"Energy: {summary['EnergyConsumed']/1000:.1f}kJ, Relocations: {summary['NumRelocations']:.1f})")
        print()

    # ── Save results ─────────────────────────────────────────────────────
    results_dir = os.path.join(current_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    flat = []
    for r in results:
        row = {k: v for k, v in r.items()
               if k not in ("FinalCoords", "FinalUserCoords", "CoverageHistory")}
        flat.append(row)
    df = pd.DataFrame(flat)
    csv_path = os.path.join(results_dir, 'deployment_performance.csv')
    df.to_csv(csv_path, index=False)

    # Persist the coverage time series so figures can be regenerated
    # without re-running the experiment.
    with open(os.path.join(results_dir, 'coverage_histories.json'), 'w') as f:
        json.dump(coverage_histories, f)

    # ── Dashboard (required figures only) ────────────────────────────────
    dashboard = DeploymentDashboard(os.path.join(results_dir, 'dashboard'))
    dashboard.clear_old_figures()
    dashboard.plot_coverage_over_time(
        coverage_histories,
        event_start=DeploymentSimulationWrapper.EVENT_START,
        plan_slot=DeploymentSimulationWrapper.PLAN_SLOT,
        num_users=500,
    )
    dashboard.plot_success_vs_users(df)
    dashboard.plot_energy_vs_coverage(df)
    if map_data:
        dashboard.plot_deployment_map(
            map_data["before"], map_data["after"], map_data["users"],
            map_data["event"],
            coverage_radius=DeploymentSimulationWrapper.COVERAGE_RADIUS,
            area=config.AREA_X, method_name="Predictive HKPSO",
        )

    # ── Summary table ────────────────────────────────────────────────────
    print(f"  {'Method':>11} | {'Coverage%':>9} | {'Avg Delay':>9} | "
          f"{'Success%':>8} | {'Energy kJ':>9} | {'Relocations':>11}")
    print(f"  {'-'*11}-+-{'-'*9}-+-{'-'*9}-+-{'-'*8}-+-{'-'*9}-+-{'-'*11}")
    for m in methods:
        rows = df[df['Method'] == m]
        print(f"  {m:>11} | {rows['CoverageRatio'].mean()*100:>8.1f}% | "
              f"{rows['AvgDelay'].mean():>8.3f}s | "
              f"{rows['SuccessRate'].mean()*100:>7.1f}% | "
              f"{rows['EnergyConsumed'].mean()/1000:>9.1f} | "
              f"{rows['NumRelocations'].mean():>11.1f}")

    print(f"\n  Experiment results saved to {csv_path}")
    print(f"  Dashboard plots saved to {os.path.join(results_dir, 'dashboard')}\n")
    print("=" * 60)
    print("  PHASE 7 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_phase7()
