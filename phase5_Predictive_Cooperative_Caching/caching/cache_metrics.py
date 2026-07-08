"""
Cache Metrics
=============
Defines data structures for summarizing caching performance.
"""

from dataclasses import dataclass

@dataclass
class CachePerformance:
    method_name: str
    num_users: int
    hit_ratio: float           # Local + Neighbor
    local_hit_ratio: float
    neighbor_hit_ratio: float
    avg_delay: float           # Mean end-to-end task delay (s)
    backhaul_traffic_gb: float # Total data fetched from cloud
    cache_utilization: float   # Average cache utilization %
    success_rate: float = 0.0  # Fraction of tasks meeting their deadline
    cache_size_gb: float = 2.0 # Per-UAV cache capacity used in the run
