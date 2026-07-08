"""
Migration Metrics
=================
Dataclass for tracking migration performance.
"""

from dataclasses import dataclass

@dataclass
class MigrationPerformance:
    method_name: str
    num_users: int
    avg_delay: float
    success_rate: float           # Fraction of tasks meeting their deadline
    jain_fairness: float          # Jain's Fairness Index (1.0 = perfectly balanced)
    congestion_instances: int     # Number of times a UAV exceeded 85% CPU
    total_migration_cost_gb: float  # Total data transferred for migrations
    throughput: int               # Total tasks completed successfully
