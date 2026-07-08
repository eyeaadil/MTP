"""
Visualization — Performance Plots
==================================
Generates 5 publication-quality graphs from simulation results.

Graphs:
    1. Users vs Average Delay
    2. Users vs Task Success Rate
    3. UAV Load Distribution (bar chart)
    4. CPU Utilization per UAV (bar chart)
    5. Users vs Throughput
"""

import os
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from typing import List

from metrics.metrics import MetricsResult


# ─── Plot Style ──────────────────────────────────────────────────────────────

COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800']
MARKERS = ['o', 's', '^', 'D', 'v']

def _setup_style():
    """Apply a clean research-paper plot style."""
    plt.rcParams.update({
        'figure.figsize': (8, 5),
        'figure.dpi': 150,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'lines.linewidth': 2,
        'lines.markersize': 8,
    })


# ─── Graph 1: Users vs Delay ────────────────────────────────────────────────

def plot_users_vs_delay(results: List[MetricsResult], output_dir: str) -> str:
    """Plot average delay vs number of users."""
    _setup_style()
    fig, ax = plt.subplots()

    users = [r.num_users for r in results]
    delays = [r.avg_delay for r in results]

    ax.plot(users, delays, color=COLORS[0], marker=MARKERS[0],
            linewidth=2.5, markersize=9, label='Avg Delay')
    ax.fill_between(users, delays, alpha=0.1, color=COLORS[0])

    ax.set_xlabel('Number of Users')
    ax.set_ylabel('Average Delay (seconds)')
    ax.set_title('Users vs Average Task Delay')
    ax.set_xticks(users)
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'users_vs_delay.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 2: Users vs Success Rate ─────────────────────────────────────────

def plot_users_vs_success_rate(results: List[MetricsResult], output_dir: str) -> str:
    """Plot task success rate vs number of users."""
    _setup_style()
    fig, ax = plt.subplots()

    users = [r.num_users for r in results]
    rates = [r.success_rate * 100 for r in results]

    ax.plot(users, rates, color=COLORS[2], marker=MARKERS[1],
            linewidth=2.5, markersize=9, label='Success Rate')
    ax.fill_between(users, rates, alpha=0.1, color=COLORS[2])

    ax.set_xlabel('Number of Users')
    ax.set_ylabel('Task Success Rate (%)')
    ax.set_title('Users vs Task Success Rate')
    ax.set_xticks(users)
    ax.set_ylim(0, 105)
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'users_vs_success_rate.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 3: UAV Load Distribution ─────────────────────────────────────────

def plot_uav_load_distribution(results: List[MetricsResult], output_dir: str) -> str:
    """Bar chart of tasks processed per UAV for each user count."""
    _setup_style()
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
    ax.set_title('UAV Load Distribution')
    ax.set_xticks(index)
    ax.set_xticklabels([f'UAV {uid}' for uid in uav_ids])
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'uav_load_distribution.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 4: CPU Utilization ────────────────────────────────────────────────

def plot_cpu_utilization(results: List[MetricsResult], output_dir: str) -> str:
    """Bar chart of CPU utilization per UAV for each user count."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    uav_ids = sorted(results[0].uav_cpu_utilizations.keys())
    n_groups = len(uav_ids)
    n_bars = len(results)
    bar_width = 0.15
    index = np.arange(n_groups)

    for i, r in enumerate(results):
        utils = [r.uav_cpu_utilizations[uid] * 100 for uid in uav_ids]
        offset = (i - n_bars / 2 + 0.5) * bar_width
        ax.bar(index + offset, utils, bar_width,
               color=COLORS[i % len(COLORS)],
               label=f'{r.num_users} Users',
               alpha=0.85, edgecolor='white', linewidth=0.5)

    ax.set_xlabel('UAV ID')
    ax.set_ylabel('CPU Utilization (%)')
    ax.set_title('UAV CPU Utilization')
    ax.set_xticks(index)
    ax.set_xticklabels([f'UAV {uid}' for uid in uav_ids])
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'cpu_utilization.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 5: Users vs Throughput ────────────────────────────────────────────

def plot_users_vs_throughput(results: List[MetricsResult], output_dir: str) -> str:
    """Plot throughput (successful tasks per second) vs number of users."""
    _setup_style()
    fig, ax = plt.subplots()

    users = [r.num_users for r in results]
    throughputs = [r.throughput for r in results]

    ax.plot(users, throughputs, color=COLORS[3], marker=MARKERS[2],
            linewidth=2.5, markersize=9, label='Throughput')
    ax.fill_between(users, throughputs, alpha=0.1, color=COLORS[3])

    ax.set_xlabel('Number of Users')
    ax.set_ylabel('Throughput (tasks/sec)')
    ax.set_title('Users vs Throughput')
    ax.set_xticks(users)
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'users_vs_throughput.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 6: Queue Length vs Time ──────────────────────────────────────────

def plot_queue_vs_time(results: List[MetricsResult], output_dir: str) -> str:
    """Plot total queue length over time for each user scenario."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, r in enumerate(results):
        if not r.queue_history:
            continue
        slots = range(len(r.queue_history))
        ax.plot(slots, r.queue_history, color=COLORS[i % len(COLORS)], 
                label=f'{r.num_users} Users', linewidth=2)

    ax.set_xlabel('Time Slot')
    ax.set_ylabel('Total Queue Length (Tasks)')
    ax.set_title('Queue Buildup Over Time')
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'queue_vs_time.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Graph 7: CPU Utilization vs Time ───────────────────────────────────────

def plot_cpu_vs_time(results: List[MetricsResult], output_dir: str) -> str:
    """Plot average CPU utilization over time for each user scenario."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, r in enumerate(results):
        if not r.cpu_history:
            continue
        slots = range(len(r.cpu_history))
        ax.plot(slots, r.cpu_history, color=COLORS[i % len(COLORS)], 
                label=f'{r.num_users} Users', linewidth=2)

    ax.set_xlabel('Time Slot')
    ax.set_ylabel('Average CPU Utilization (%)')
    ax.set_title('CPU Utilization Over Time')
    ax.legend()
    plt.tight_layout()

    path = os.path.join(output_dir, 'cpu_vs_time.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


# ─── Generate All Plots ─────────────────────────────────────────────────────

def generate_all_plots(results: List[MetricsResult], output_dir: str) -> None:
    """Generate all 5 performance plots."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n  Generating plots...")
    plot_users_vs_delay(results, output_dir)
    plot_users_vs_success_rate(results, output_dir)
    plot_uav_load_distribution(results, output_dir)
    plot_cpu_utilization(results, output_dir)
    plot_users_vs_throughput(results, output_dir)
    plot_queue_vs_time(results, output_dir)
    plot_cpu_vs_time(results, output_dir)
    print(f"  All plots saved to: {output_dir}")
