"""
Cache Dashboard
===============
Generates only the required Phase 5 figures:

  1. hit_ratio_vs_cache_size.png — the headline result: cooperative hit
     ratio as per-UAV cache capacity grows (fixed user count).
  2. hit_ratio_vs_users.png     — scalability of the hit ratio with load.
  3. avg_delay_vs_users.png     — end-to-end delay benefit of caching.
  4. backhaul_vs_users.png      — cloud backhaul traffic saved.

Stale figures in the output directory are removed first.
"""

import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List
from .cache_metrics import CachePerformance

METHOD_STYLES = {
    'Random':   {'color': '#9E9E9E', 'marker': 's', 'linestyle': '--'},
    'LRU':      {'color': '#1976D2', 'marker': '^', 'linestyle': '-.'},
    'LFU':      {'color': '#F9A825', 'marker': 'v', 'linestyle': ':'},
    'Proposed': {'color': '#C62828', 'marker': 'o', 'linestyle': '-'},
}


def _setup_style():
    plt.rcParams.update({
        'figure.figsize': (9, 5.5),
        'figure.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 12,
        'font.family': 'serif',
    })


def _line_plot(results: List[CachePerformance], x_attr: str, y_fn, xlabel: str,
               ylabel: str, title: str, path: str, percent: bool = False):
    fig, ax = plt.subplots()
    methods = list(dict.fromkeys(r.method_name for r in results))
    for m in methods:
        rows = sorted([r for r in results if r.method_name == m],
                      key=lambda r: getattr(r, x_attr))
        x = [getattr(r, x_attr) for r in rows]
        y = [y_fn(r) * (100 if percent else 1) for r in rows]
        style = METHOD_STYLES.get(m, {})
        ax.plot(x, y, linewidth=2, markersize=7, label=m, **style)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if percent:
        ax.set_ylim(0, 100)
    ax.legend(title='Caching Method')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def generate_cache_dashboard(user_sweep: List[CachePerformance],
                             size_sweep: List[CachePerformance],
                             output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    _setup_style()
    for old in glob.glob(os.path.join(output_dir, "*.png")):
        os.remove(old)

    if size_sweep:
        fixed_users = size_sweep[0].num_users
        _line_plot(size_sweep, 'cache_size_gb', lambda r: r.hit_ratio,
                   'Per-UAV Cache Capacity (GB)', 'Cooperative Hit Ratio (%)',
                   f'Cache Hit Ratio vs Cache Size ({fixed_users} users)',
                   os.path.join(output_dir, "hit_ratio_vs_cache_size.png"),
                   percent=True)

    if user_sweep:
        fixed_size = user_sweep[0].cache_size_gb
        _line_plot(user_sweep, 'num_users', lambda r: r.hit_ratio,
                   'Number of Users', 'Cooperative Hit Ratio (%)',
                   f'Cache Hit Ratio vs Network Load ({fixed_size:.0f} GB/UAV)',
                   os.path.join(output_dir, "hit_ratio_vs_users.png"),
                   percent=True)

        _line_plot(user_sweep, 'num_users', lambda r: r.avg_delay,
                   'Number of Users', 'Average Task Delay (s)',
                   'End-to-End Delay vs Network Load',
                   os.path.join(output_dir, "avg_delay_vs_users.png"))

        _line_plot(user_sweep, 'num_users', lambda r: r.backhaul_traffic_gb,
                   'Number of Users', 'Cloud Backhaul Traffic (GB)',
                   'Backhaul Traffic vs Network Load',
                   os.path.join(output_dir, "backhaul_vs_users.png"))
