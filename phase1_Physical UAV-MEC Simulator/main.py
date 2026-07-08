"""
Phase 1 — UAV-MEC Network Simulator
=====================================
Main entry point.

Runs the full simulation across all user counts (100–500),
generates metrics, CSV files, and performance plots.

Usage:
    python3 main.py

Google Colab:
    Works directly when repo is cloned — sys.path is set automatically.
"""

import os
import sys
import time
import pandas as pd

# ── Ensure project root is on sys.path (Colab & script compatibility) ────
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import USER_COUNTS, SIMULATION_TIME, TIME_SLOT_DURATION, RANDOM_SEED
from simulator.environment import SimulationEnvironment
from metrics.metrics import MetricsCollector, MetricsResult
from visualization.plots import generate_all_plots


# ─── Output Directory ────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(_PROJECT_ROOT, 'results')


def run_all_simulations():
    """Run simulation for each user count and collect results."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = []       # List[MetricsResult]
    all_task_logs = []     # List[dict] for CSV export

    print("=" * 60)
    print("  PHASE 1 — UAV-MEC NETWORK SIMULATOR")
    print("=" * 60)

    start_time = time.time()

    for i, num_users in enumerate(USER_COUNTS):
        # Use a different seed per run so user positions change,
        # but results remain reproducible
        seed = RANDOM_SEED + i

        # Create and run environment
        env = SimulationEnvironment(num_users=num_users, seed=seed)
        tasks = env.run()

        # Compute metrics
        total_time = env.get_total_simulation_time()
        metrics = MetricsCollector.compute(
            tasks=tasks,
            uav_loads=env.get_uav_loads(),
            uav_cpu_utils=env.get_uav_cpu_utilizations(),
            num_users=num_users,
            total_time=total_time,
            queue_history=env.queue_history,
            cpu_history=env.cpu_history,
        )

        # Print metrics summary
        print(metrics.summary())
        all_results.append(metrics)

        # Collect task logs for CSV
        for task in tasks:
            log = task.to_log_dict()
            log["Num_Users_Scenario"] = num_users
            all_task_logs.append(log)

    elapsed = time.time() - start_time

    # ── Save Results CSV ─────────────────────────────────────────────────
    results_csv_path = os.path.join(RESULTS_DIR, 'simulation_results.csv')
    results_df = pd.DataFrame([r.to_csv_row() for r in all_results])
    results_df.to_csv(results_csv_path, index=False)
    print(f"\n  Results CSV saved: {results_csv_path}")

    # ── Save Task Logs CSV ───────────────────────────────────────────────
    logs_csv_path = os.path.join(RESULTS_DIR, 'task_logs.csv')
    logs_df = pd.DataFrame(all_task_logs)
    logs_df.to_csv(logs_csv_path, index=False)
    print(f"  Task logs CSV saved: {logs_csv_path}")
    print(f"  Total task log entries: {len(all_task_logs)}")

    # ── Generate Plots ───────────────────────────────────────────────────
    generate_all_plots(all_results, RESULTS_DIR)

    # ── Final Summary ────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  SIMULATION COMPLETE")
    print(f"  Total time: {elapsed:.2f} seconds")
    print(f"  Results in: {RESULTS_DIR}")
    print(f"{'=' * 60}")

    # Print results table
    print(f"\n  {'Users':>6} | {'Avg Delay':>10} | {'Success%':>9} | "
          f"{'Throughput':>10} | {'Load Std':>9}")
    print(f"  {'-'*6}-+-{'-'*10}-+-{'-'*9}-+-{'-'*10}-+-{'-'*9}")
    for r in all_results:
        print(f"  {r.num_users:>6} | {r.avg_delay:>10.4f} | "
              f"{r.success_rate*100:>8.2f}% | "
              f"{r.throughput:>10.2f} | {r.load_balance_std:>9.2f}")

    return all_results


if __name__ == '__main__':
    run_all_simulations()
