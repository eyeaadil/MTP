"""
Scenario Dashboard
==================
Generates only the required, paper-ready figures for Phase 4:

  1. vae_training_loss.png   — CVAE reconstruction / KL / validation curves
                               (the "Generative Loss Curve" of the framework).
  2. scenario_forecasts.png  — 2x2 fan chart: recent history + generated
                               scenario trajectories with 95% prediction
                               intervals for demand, queue, delay, CPU.
  3. scenario_risk_profile.png — scenario probabilities colored by the
                               AI-classified congestion level.

Any previously generated figures in the output directory are removed so
only the current set remains.
"""

import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional

from .scenario_generator import Scenario

SCENARIO_COLORS = ['#2E7D32', '#1976D2', '#F9A825', '#E64A19', '#B71C1C', '#4A148C']
CONGESTION_COLORS = {"Low": "#2E7D32", "Medium": "#F9A825", "High": "#C62828"}


def _setup_style():
    plt.rcParams.update({
        'figure.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 11,
        'font.family': 'serif',
    })


def _clear_old_figures(output_dir: str):
    """Remove stale figures so the dashboard only contains the current set."""
    for old in glob.glob(os.path.join(output_dir, "*.png")):
        os.remove(old)


def _plot_vae_loss(history: Dict[str, List[float]], output_dir: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.arange(1, len(history["total_loss"]) + 1)
    ax.plot(epochs, history["recon_loss"], linewidth=2, label='Reconstruction Loss', color='#1976D2')
    ax.plot(epochs, history["kl_loss"], linewidth=2, label='KL Divergence', color='#E64A19')
    ax.plot(epochs, history["total_loss"], linewidth=2, label='Total Loss', color='#2E7D32')
    ax.plot(epochs, history["val_loss"], linewidth=2, linestyle='--', label='Validation Loss', color='#616161')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Conditional VAE Training — Generative Loss Curve')
    ax.set_yscale('log')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "vae_training_loss.png"))
    plt.close(fig)


def _plot_fan_charts(scenarios: List[Scenario], history_df, output_dir: str,
                     history_tail: int = 48):
    """History tail + per-scenario mean trajectories with 95% PI bands."""
    panels = [
        ("task_demand", "task_demand", "Task Demand (tasks/slot)"),
        ("queue_length", "queue_length_uav0", "Queue Length (UAV 0)"),
        ("avg_delay", "avg_delay", "Average Delay (s)"),
        ("cpu_usage", "avg_cpu_usage", "CPU Utilization"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (attr, hist_col, ylabel) in zip(axes.ravel(), panels):
        # Recent history for context
        if history_df is not None and hist_col in history_df.columns:
            hist = history_df[hist_col].values[-history_tail:]
            ax.plot(np.arange(-len(hist) + 1, 1), hist, color='black',
                    linewidth=1.2, alpha=0.7, label='Twin History')

        for i, sc in enumerate(scenarios):
            vals = getattr(sc, attr)
            if not vals:
                continue
            if isinstance(vals, dict):
                vals = list(vals.values())[0]
                
            steps = np.arange(1, len(vals) + 1)
            color = SCENARIO_COLORS[i % len(SCENARIO_COLORS)]
            ax.plot(steps, vals, marker='o', markersize=3, linewidth=2, color=color,
                    label=f"{sc.label} ({sc.probability*100:.0f}%)")

            lb_key = attr if attr in sc.lower_bound else hist_col
            if lb_key in sc.lower_bound and lb_key in sc.upper_bound:
                lower, upper = sc.lower_bound[lb_key], sc.upper_bound[lb_key]
                if len(lower) == len(steps):
                    ax.fill_between(steps, lower, upper, color=color, alpha=0.12)

        ax.axvline(0.5, color='grey', linestyle=':', linewidth=1)
        ax.set_xlabel('Forecast Step')
        ax.set_ylabel(ylabel)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(len(labels), 5), frameon=False)
    fig.suptitle('Generated Future Scenarios — 12-Step Horizon with 95% Prediction Intervals', y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(os.path.join(output_dir, "scenario_forecasts.png"))
    plt.close(fig)


def _plot_risk_profile(scenarios: List[Scenario], output_dir: str):
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [s.label for s in scenarios]
    probs = [s.probability * 100 for s in scenarios]
    colors = [CONGESTION_COLORS.get(s.congestion_level, '#607D8B') for s in scenarios]

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, probs, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Occurrence Probability (%)')
    ax.set_title('Scenario Probabilities and AI-Classified Congestion Risk')

    for bar, sc in zip(bars, scenarios):
        w = bar.get_width()
        ax.annotate(f'{w:.1f}%  [{sc.congestion_level} Congestion]',
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points",
                    ha='left', va='center', fontsize=10, weight='bold')

    ax.set_xlim(0, max(probs) * 1.45 if probs else 100)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "scenario_risk_profile.png"))
    plt.close(fig)


def generate_scenario_dashboard(scenarios: List[Scenario], output_dir: str,
                                vae_history: Optional[Dict[str, List[float]]] = None,
                                history_df=None):
    """Generate the three required Phase 4 figures (removing any stale ones)."""
    os.makedirs(output_dir, exist_ok=True)
    _setup_style()
    _clear_old_figures(output_dir)

    if vae_history:
        _plot_vae_loss(vae_history, output_dir)
    _plot_fan_charts(scenarios, history_df, output_dir)
    _plot_risk_profile(scenarios, output_dir)
