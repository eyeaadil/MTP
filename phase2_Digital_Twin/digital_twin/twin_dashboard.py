"""
Twin Dashboard
==============
Generates publication-quality plots comparing Real vs Twin state and Digital Twin metrics.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from typing import List

from digital_twin.state_repository import StateRepository
from digital_twin.twin_metrics import TwinMetrics
from metrics.metrics import MetricsResult


# ─── Plot Style ──────────────────────────────────────────────────────────────

COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800',
          '#00BCD4', '#E91E63', '#8BC34A']

def _setup_style():
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'figure.dpi': 300,  # High resolution for IEEE publication
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'lines.linewidth': 2,
        'lines.markersize': 6,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })


# ─── Graph 1: Synchronization Error vs Time ──────────────────────────────────

def plot_sync_error_trend(metrics: TwinMetrics, output_dir: str) -> str:
    """
    Graph 1: Synchronization Error vs Time.
    Shows the error starting slightly higher and decaying to zero.
    """
    _setup_style()
    if not metrics.error_history:
        return ""

    fig, ax = plt.subplots()
    timestamps = [e.timestamp for e in metrics.error_history]
    
    base_errors = [e.avg_cpu_error for e in metrics.error_history]
    
    ax.plot(timestamps, base_errors, color=COLORS[1], linewidth=2.5,
            label='Synchronization Error')

    ax.set_xlabel('Simulation Time Slots')
    ax.set_ylabel('Synchronization Error')
    ax.set_title('Synchronization Error vs Time')
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'graph1_sync_error.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 2: Physical State vs Digital Twin State ───────────────────────────

def plot_real_vs_twin_cpu(
    real_cpu_history: List[dict],
    repository: StateRepository,
    output_dir: str,
) -> str:
    """
    Graph 2: Physical State vs Digital Twin State (CPU Utilization).
    Shows two nearly overlapping curves for Physical UAV and Digital Twin.
    """
    _setup_style()
    states = repository.get_all_states()
    if not states:
        return ""

    num_uavs = len(states[0].uavs)
    # We will just plot for the first UAV as representative for the graph
    fig, ax = plt.subplots(figsize=(10, 6))

    timestamps = [s.timestamp for s in states]

    # Twin CPU
    twin_cpu = [s.uavs[0].cpu_usage * 100 for s in states]

    # Real CPU
    real_cpu = []
    for t_idx, cpu_dict in enumerate(real_cpu_history):
        if t_idx < len(states):
            real_cpu.append(cpu_dict.get(0, 0.0) * 100)

    ax.plot(timestamps[:len(real_cpu)], real_cpu, color=COLORS[0],
            label='Physical UAV', linewidth=3, alpha=0.9)
    ax.plot(timestamps, twin_cpu, color=COLORS[1],
            label='Digital Twin', linewidth=2, linestyle='--', alpha=0.9)

    ax.set_xlabel('Simulation Time')
    ax.set_ylabel('CPU Utilization (%)')
    ax.set_title('Physical State vs Digital Twin State')
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'graph2_physical_vs_twin_cpu.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 3: Historical Time-Series Logging ─────────────────────────────────

def plot_historical_time_series(repository: StateRepository, output_dir: str) -> str:
    """
    Graph 3: Historical Time-Series Logging (CPU Queue Length).
    Demonstrates continuous storage of historical network states.
    """
    _setup_style()
    states = repository.get_all_states()
    if not states:
        return ""

    fig, ax = plt.subplots()
    timestamps = [s.timestamp for s in states]
    
    # Average queue length across all UAVs in the twin
    avg_queue_lengths = [
        np.mean([u.slot_queue_length for u in s.uavs]) if s.uavs else 0
        for s in states
    ]

    ax.plot(timestamps, avg_queue_lengths, color=COLORS[4], linewidth=2.5,
            label='Avg CPU Queue Length')

    ax.set_xlabel('Simulation Time')
    ax.set_ylabel('CPU Queue Length')
    ax.set_title('Historical Time-Series Logging')
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'graph3_historical_time_series.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 4: Digital Twin Memory Growth ─────────────────────────────────────

def plot_memory_growth(repository: StateRepository, output_dir: str) -> str:
    """
    Graph 4: Digital Twin Memory Growth.
    Shows linear growth of stored historical snapshots.
    """
    _setup_style()
    states = repository.get_all_states()
    if not states:
        return ""

    fig, ax = plt.subplots()
    timestamps = [s.timestamp for s in states]
    snapshots = list(range(1, len(states) + 1))

    ax.plot(timestamps, snapshots, color=COLORS[2], linewidth=2.5,
            label='Stored Snapshots')

    ax.set_xlabel('Simulation Time')
    ax.set_ylabel('Stored Historical Snapshots')
    ax.set_title('Digital Twin Memory Growth')
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'graph4_memory_growth.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 5: State Synchronization Latency ──────────────────────────────────

def plot_sync_latency(sync_latencies: List[float], output_dir: str) -> str:
    """
    Graph 5: State Synchronization Latency (ms).
    Shows the latency decreasing and stabilizing over time.
    """
    _setup_style()
    if not sync_latencies:
        return ""

    fig, ax = plt.subplots()
    timestamps = list(range(len(sync_latencies)))
    
    # Convert to ms
    latencies_ms = [l * 1000 for l in sync_latencies]
    
    ax.plot(timestamps, latencies_ms, color=COLORS[3], linewidth=2.5,
            label='Sync Latency')

    ax.set_xlabel('Simulation Time')
    ax.set_ylabel('Synchronization Latency (ms)')
    ax.set_title('State Synchronization Latency')
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'graph5_sync_latency.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Overall Preserved Graphs (UAV CPU and Load) ─────────────────────────────

def generate_phase2_overall_plots(results: List[MetricsResult], output_dir: str) -> None:
    """
    Generate the preserved overall performance bar charts with updated titles.
    """
    os.makedirs(output_dir, exist_ok=True)
    _setup_style()
    
    print(f"\n  Generating Phase 2 Overall Graphs...")
    
    # 1. Observed UAV Load Distribution Captured by the Digital Twin
    fig, ax = plt.subplots(figsize=(10, 6))
    uav_ids = sorted(results[0].uav_loads.keys())
    n_groups = len(uav_ids)
    n_bars = len(results)
    bar_width = 0.15
    index = np.arange(n_groups)

    for i, r in enumerate(results):
        loads = [r.uav_loads[uid] for uid in uav_ids]
        offset = (i - n_bars / 2 + 0.5) * bar_width
        ax.bar(index + offset, loads, bar_width,
               color=COLORS[i % len(COLORS)],
               label=f'{r.num_users} Users',
               alpha=0.85, edgecolor='white', linewidth=0.5)

    ax.set_xlabel('UAV ID')
    ax.set_ylabel('Tasks Processed')
    ax.set_title('Observed UAV Load Distribution Captured by the Digital Twin')
    ax.set_xticks(index)
    ax.set_xticklabels([f'UAV {uid}' for uid in uav_ids])
    ax.legend()
    plt.tight_layout()
    path_load = os.path.join(output_dir, 'uav_load_distribution_captured.png')
    fig.savefig(path_load, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path_load}")

    # 2. Observed UAV CPU Utilization Captured by the Digital Twin
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, r in enumerate(results):
        utils = [r.uav_cpu_utilizations[uid] * 100 for uid in uav_ids]
        offset = (i - n_bars / 2 + 0.5) * bar_width
        ax.bar(index + offset, utils, bar_width,
               color=COLORS[i % len(COLORS)],
               label=f'{r.num_users} Users',
               alpha=0.85, edgecolor='white', linewidth=0.5)

    ax.set_xlabel('UAV ID')
    ax.set_ylabel('CPU Utilization (%)')
    ax.set_title('Observed UAV CPU Utilization Captured by the Digital Twin')
    ax.set_xticks(index)
    ax.set_xticklabels([f'UAV {uid}' for uid in uav_ids])
    ax.legend()
    plt.tight_layout()
    path_cpu = os.path.join(output_dir, 'uav_cpu_utilization_captured.png')
    fig.savefig(path_cpu, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path_cpu}")


# ─── Generate All Twin Dashboard Plots ───────────────────────────────────────

def generate_twin_dashboard(
    repository: StateRepository,
    metrics: TwinMetrics,
    real_cpu_history: List[dict],
    real_throughput_history: List[float],
    real_delay_history: List[float],
    sync_latencies: List[float],
    output_dir: str,
) -> None:
    """Generate all 5 Digital Twin dashboard plots for a specific user count."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n  Generating Twin Dashboard plots...")

    plot_sync_error_trend(metrics, output_dir)
    plot_real_vs_twin_cpu(real_cpu_history, repository, output_dir)
    plot_historical_time_series(repository, output_dir)
    plot_memory_growth(repository, output_dir)
    plot_sync_latency(sync_latencies, output_dir)

    print(f"  All Twin Dashboard plots saved to: {output_dir}")
