"""
Phase 6 — Predictive Service Migration Experiment
=================================================
Evaluates proactive service migration powered by the Digital Twin's scenario
generation against baselines (No Migration, Random, Reactive).

Each method is averaged over multiple independent seeds for statistical
robustness — the same approach used in Phase 7.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from typing import List

_PHASE6_ROOT = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_PHASE6_ROOT, '..'))
for p in ['phase1_Physical UAV-MEC Simulator', 'phase2_Digital_Twin',
          'phase3_Generative_AI_Prediction', 'phase4_Scenario_Generation',
          'phase5_Predictive_Cooperative_Caching',
          'phase6_Predictive_Service_Migration']:
    path = os.path.join(_PROJECT_ROOT, p)
    if path not in sys.path:
        sys.path.insert(0, path)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config  # type: ignore[import]
from migration.migration_baselines import MigrationSimulationWrapper
from migration.migration_metrics import MigrationPerformance
from migration.migration_dashboard import generate_migration_dashboard

PHASE4_RESULTS = os.path.join(_PROJECT_ROOT, 'phase4_Scenario_Generation', 'results')


def load_scenarios():
    """Load Phase 4 future scenarios with all current fields."""
    from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario  # type: ignore[import]

    scenario_path = os.path.join(PHASE4_RESULTS, "future_scenarios.json")
    if not os.path.exists(scenario_path):
        print(f"Warning: Could not find scenarios at {scenario_path}.")
        return []

    scenarios = []
    with open(scenario_path, 'r') as f:
        data = json.load(f)
        for d in data:
            sc = Scenario(
                scenario_id=d["scenario_id"],
                probability=d["probability"],
                task_demand=d.get("task_demand", []),
                service_popularity=d.get("service_popularity", {}),
                cpu_usage=d.get("cpu_usage", []),
                bandwidth_usage=d.get("bandwidth_usage", []),
                queue_length=d.get("queue_length", []),
                avg_delay=d.get("avg_delay", []),
                uav_load=d.get("uav_load", []),
                congestion_level=d.get("congestion_level", "Low"),
                hotspot_location=tuple(d.get("hotspot_location", (0.0, 0.0))),
                label=d.get("label", "Normal"),
                explanation=d.get("explanation", []),
                recommendations=d.get("recommendations", []),
            )
            scenarios.append(sc)
    return scenarios


def run_phase6():
    RESULTS_DIR = os.path.join(_PHASE6_ROOT, 'results')
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  PHASE 6 — PREDICTIVE SERVICE MIGRATION")
    print("=" * 60)

    scenarios = load_scenarios()
    if scenarios:
        print(f"  Loaded {len(scenarios)} future scenarios from Digital Twin.")
        for sc in scenarios:
            print(f"    - {sc.label}: Prob={sc.probability*100:.1f}%, "
                  f"Congestion={sc.congestion_level}")
    else:
        print("  Proceeding without scenarios.")

    # Simulation parameters
    config.SIMULATION_TIME = 200

    # User counts for scaling simulation
    user_counts = [500, 1000, 1500, 2000]
    methods = ["No Migration", "Random", "Reactive", "Predictive"]
    seeds = [42, 43, 44]  # Average over 3 seeds for robustness

    all_results: List[MigrationPerformance] = []

    print(f"\n  Starting Evaluation (averaged over {len(seeds)} seeds)...\n")
    for users in user_counts:
        print(f"  Testing with {users} users:")
        for method in methods:
            print(f"    Running {method}...", end="", flush=True)

            seed_perfs = []
            for seed in seeds:
                sim = MigrationSimulationWrapper(
                    num_users=users, method=method,
                    scenarios=scenarios, seed=seed
                )
                summary = sim.run()

                # Compute metrics
                all_tasks = sim.env.all_tasks
                processed = [t for t in all_tasks if hasattr(t, 'total_delay')
                             and t.total_delay > 0.0]
                avg_delay = (sum(t.total_delay for t in processed) /
                             len(processed)) if processed else 0.0
                success_rate = (sum(1 for t in processed if t.success) /
                                len(processed)) if processed else 0.0

                seed_perfs.append({
                    'avg_delay': avg_delay,
                    'success_rate': success_rate,
                    'jain_fairness': summary['avg_jain_fairness'],
                    'congestion_instances': summary['congestion_instances'],
                    'total_migration_cost_gb': summary['total_migration_cost_gb'],
                    'throughput': len(processed),
                })

            # Average across seeds
            perf = MigrationPerformance(
                method_name=method,
                num_users=users,
                avg_delay=float(np.mean([s['avg_delay'] for s in seed_perfs])),
                success_rate=float(np.mean([s['success_rate'] for s in seed_perfs])),
                jain_fairness=float(np.mean([s['jain_fairness'] for s in seed_perfs])),
                congestion_instances=int(np.mean([s['congestion_instances'] for s in seed_perfs])),
                total_migration_cost_gb=float(np.mean([s['total_migration_cost_gb'] for s in seed_perfs])),
                throughput=int(np.mean([s['throughput'] for s in seed_perfs])),
            )
            all_results.append(perf)
            print(f" Done. (Delay: {perf.avg_delay:.3f}s, "
                  f"Success: {perf.success_rate*100:.1f}%, "
                  f"Fairness: {perf.jain_fairness:.3f}, "
                  f"Cost: {perf.total_migration_cost_gb:.1f}GB)")
        print()

    # ── Save results ─────────────────────────────────────────────────────
    results_df = pd.DataFrame([vars(r) for r in all_results])
    csv_path = os.path.join(RESULTS_DIR, "migration_performance.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"  Experiment results saved to {csv_path}")

    # ── Dashboard ────────────────────────────────────────────────────────
    dashboard_dir = os.path.join(RESULTS_DIR, "dashboard")
    # Clear old plots
    if os.path.exists(dashboard_dir):
        for f in os.listdir(dashboard_dir):
            os.remove(os.path.join(dashboard_dir, f))
    generate_migration_dashboard(all_results, dashboard_dir)
    print(f"  Dashboard plots saved to {dashboard_dir}")

    # ── Summary table ────────────────────────────────────────────────────
    print(f"\n  {'Method':>13} | {'Avg Delay':>9} | {'Success%':>8} | "
          f"{'Fairness':>8} | {'Cost GB':>8}")
    print(f"  {'-'*13}-+-{'-'*9}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
    for m in methods:
        rows = [r for r in all_results if r.method_name == m]
        if not rows:
            continue
        print(f"  {m:>13} | "
              f"{np.mean([r.avg_delay for r in rows]):>8.3f}s | "
              f"{np.mean([r.success_rate for r in rows])*100:>7.1f}% | "
              f"{np.mean([r.jain_fairness for r in rows]):>8.3f} | "
              f"{np.mean([r.total_migration_cost_gb for r in rows]):>8.1f}")

    print(f"\n{'=' * 60}")
    print(f"  PHASE 6 COMPLETE")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    run_phase6()
