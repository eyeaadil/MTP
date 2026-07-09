"""
Deployment Dashboard
====================
Generates only the required, reviewer-grade Phase 7 figures:

  1. coverage_over_time.png  — coverage ratio per slot around the flash-crowd
     event: shows Predictive pre-positioning BEFORE the crowd arrives while
     Reactive dips and recovers late. The core proactivity evidence.
  2. success_vs_users.png    — deadline success rate vs network load. Under
     flash-crowd overload the raw delay metric saturates near the deadline
     for every method, so success rate is the discriminating end-to-end
     metric.
  3. energy_vs_coverage.png  — Pareto view: flight energy spent vs coverage
     achieved; Predictive should sit top-left (high coverage, low energy).
  4. deployment_map.png      — actual final UAV/user positions with flight
     vectors and the realized event location (real simulation state, not
     synthetic points).
"""

import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_STYLES = {
    'Fixed':      {'color': '#9E9E9E', 'marker': 's', 'linestyle': '--'},
    'Random':     {'color': '#8D6E63', 'marker': 'D', 'linestyle': ':'},
    'Reactive':   {'color': '#1976D2', 'marker': '^', 'linestyle': '-.'},
    'Predictive': {'color': '#C62828', 'marker': 'o', 'linestyle': '-'},
}


def _setup_style():
    plt.rcParams.update({
        'figure.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 12,
        'font.family': 'serif',
    })


class DeploymentDashboard:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        _setup_style()

    def clear_old_figures(self):
        """Remove stale figures before regenerating the full set."""
        for old in glob.glob(os.path.join(self.output_dir, "*.png")):
            os.remove(old)

    def plot_coverage_over_time(self, histories: dict, event_start: int,
                                plan_slot: int, num_users: int):
        """histories: method -> list of per-slot coverage ratios."""
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for method, hist in histories.items():
            style = METHOD_STYLES.get(method, {})
            ax.plot(np.arange(len(hist)), np.array(hist) * 100, linewidth=2,
                    label=method, color=style.get('color'),
                    linestyle=style.get('linestyle', '-'))

        ax.axvline(plan_slot, color='grey', linestyle=':', linewidth=1.5)
        ax.annotate('Forecast plan\nexecuted', xy=(plan_slot, 92),
                    xytext=(plan_slot - 2, 88), fontsize=10, color='dimgrey',
                    ha='right')
        ax.axvline(event_start, color='black', linestyle='--', linewidth=1.5)
        ax.annotate('Flash crowd\nbegins', xy=(event_start, 8),
                    xytext=(event_start + 3, 4), fontsize=10)

        ax.set_xlabel('Time Slot')
        ax.set_ylabel('User Coverage (%)')
        ax.set_ylim(0, 100)
        ax.set_title(f'Coverage Around the Flash-Crowd Event ({num_users} users)')
        ax.legend(title='Deployment Method', loc='lower right')
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'coverage_over_time.png'))
        plt.close(fig)

    def plot_success_vs_users(self, results_df: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for method in results_df['Method'].unique():
            rows = results_df[results_df['Method'] == method].sort_values('Users')
            style = METHOD_STYLES.get(method, {})
            ax.plot(rows['Users'], rows['SuccessRate'] * 100, linewidth=2,
                    markersize=7, label=method, **style)
        ax.set_xlabel('Number of Users')
        ax.set_ylabel('Deadline Success Rate (%)')
        ax.set_title('Task Success Rate vs Network Load')
        ax.legend(title='Deployment Method')
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'success_vs_users.png'))
        plt.close(fig)

    def plot_energy_vs_coverage(self, results_df: pd.DataFrame):
        """Pareto scatter: every (method, user-count) run is one point."""
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for method in results_df['Method'].unique():
            rows = results_df[results_df['Method'] == method]
            style = METHOD_STYLES.get(method, {})
            ax.scatter(rows['EnergyConsumed'] / 1000.0, rows['CoverageRatio'] * 100,
                       s=90, label=method, color=style.get('color'),
                       marker=style.get('marker', 'o'), edgecolor='black',
                       linewidth=0.5, alpha=0.85)
        ax.set_xlabel('Flight Energy Consumed (kJ)')
        ax.set_ylabel('Post-Event User Coverage (%)')
        ax.set_ylim(0, 100)
        ax.set_title('Energy–Coverage Trade-off (one point per load level)')
        ax.legend(title='Deployment Method', loc='lower right')
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'energy_vs_coverage.png'))
        plt.close(fig)

    def plot_deployment_map(self, before_coords: dict, after_coords: dict,
                            user_coords: list, event_xy: tuple,
                            coverage_radius: float, area: float,
                            method_name: str = "Predictive"):
        """Real simulation state: users, UAV flights, event, coverage discs."""
        fig, ax = plt.subplots(figsize=(9, 9))

        if user_coords:
            ux, uy = zip(*user_coords)
            ax.scatter(ux, uy, c='lightgray', s=8, label='Users (final positions)')

        ax.scatter(*event_xy, c='gold', marker='*', s=420, edgecolor='black',
                   linewidth=1.0, label='Flash-crowd event', zorder=5)

        colors = ['#C62828', '#1976D2', '#2E7D32', '#F9A825', '#6A1B9A']
        for i, uav_id in enumerate(before_coords):
            before_pos = before_coords[uav_id]
            bx, by = before_pos[0], before_pos[1]
            after_pos = after_coords.get(uav_id, before_pos)
            ax_, ay_ = after_pos[0], after_pos[1]
            c = colors[i % len(colors)]
            ax.scatter(bx, by, c=c, marker='x', s=110, zorder=4)
            ax.scatter(ax_, ay_, c=c, marker='o', s=140, edgecolor='black',
                       linewidth=0.8, zorder=4)
            ax.add_patch(plt.Circle((ax_, ay_), coverage_radius, color=c,
                                    alpha=0.08, zorder=1))
            if abs(bx - ax_) + abs(by - ay_) > 300.0:
                ax.annotate('', xy=(ax_, ay_), xytext=(bx, by),
                            arrowprops=dict(arrowstyle='->', color=c,
                                            lw=1.6, alpha=0.8))

        ax.scatter([], [], c='dimgray', marker='x', s=110, label='UAV start (grid)')
        ax.scatter([], [], c='dimgray', marker='o', s=140, label='UAV final (optimized)')

        ax.set_xlim(0, area)
        ax.set_ylim(0, area)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(f'{method_name} Deployment — Flight Paths and Coverage')
        ax.legend(loc='upper left', framealpha=0.9)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'deployment_map.png'))
        plt.close(fig)
