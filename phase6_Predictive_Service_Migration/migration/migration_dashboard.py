"""
Migration Dashboard
===================
Generates 3 IEEE-quality line plots for the migration experiment:
  1. Delay vs Users — headline scalability result
  2. Success Rate vs Users — reliability under load
  3. Migration Cost vs Users — overhead trade-off
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
from .migration_metrics import MigrationPerformance

# ── Professional styling ─────────────────────────────────────────────────
COLORS = {
    "No Migration": '#78909C',     # grey
    "Random":       '#FFA726',     # amber
    "Reactive":     '#42A5F5',     # blue
    "Predictive":   '#EF5350',     # red (proposed)
}
MARKERS = {
    "No Migration": 's',
    "Random":       'D',
    "Reactive":     '^',
    "Predictive":   'o',
}
LINESTYLES = {
    "No Migration": (0, (5, 5)),   # dashed
    "Random":       (0, (3, 1, 1, 1)),  # dash-dot
    "Reactive":     (0, (3, 5, 1, 5)),  # dash-dot-dot
    "Predictive":   '-',           # solid (proposed)
}


def _setup_style():
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 12,
        'font.family': 'serif',
        'axes.labelsize': 13,
        'axes.titlesize': 14,
        'legend.fontsize': 11,
    })


def _line_plot(results: List[MigrationPerformance], methods: List[str],
               users: List[int], y_key: str, ylabel: str, title: str,
               output_path: str, y_percent: bool = False,
               invert_better: bool = False):
    """Generic line plot builder for method comparison."""
    _setup_style()
    fig, ax = plt.subplots()

    for method in methods:
        method_data = sorted(
            [r for r in results if r.method_name == method],
            key=lambda r: r.num_users
        )
        x = [r.num_users for r in method_data]
        y = [getattr(r, y_key) for r in method_data]
        if y_percent:
            y = [v * 100 for v in y]

        ax.plot(x, y, marker=MARKERS.get(method, 'o'),
                linewidth=2.5 if method == "Predictive" else 1.8,
                markersize=8,
                label=method,
                color=COLORS.get(method, '#333'),
                linestyle=LINESTYLES.get(method, '-'))

    ax.set_xlabel('Number of Users')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(users)
    ax.legend(title='Migration Method', framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)


def generate_migration_dashboard(results: List[MigrationPerformance],
                                  output_dir: str):
    """Generate the 3 essential publication-quality plots."""
    os.makedirs(output_dir, exist_ok=True)

    methods = list(dict.fromkeys(r.method_name for r in results))
    users = sorted(set(r.num_users for r in results))

    # 1. Delay vs Users (headline result)
    _line_plot(results, methods, users,
               y_key='avg_delay', ylabel='Average End-to-End Delay (s)',
               title='Service Migration: Delay Scalability',
               output_path=os.path.join(output_dir, 'delay_vs_users.png'))

    # 2. Success Rate vs Users
    _line_plot(results, methods, users,
               y_key='success_rate', ylabel='Task Success Rate (%)',
               title='Service Migration: Reliability Under Load',
               output_path=os.path.join(output_dir, 'success_vs_users.png'),
               y_percent=True)

    # 3. Migration Cost vs Users
    _line_plot(results, methods, users,
               y_key='total_migration_cost_gb',
               ylabel='Migration Overhead (GB)',
               title='Service Migration: Transfer Cost',
               output_path=os.path.join(output_dir, 'cost_vs_users.png'))
