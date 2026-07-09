"""
Deployment Metrics
==================
Per-run performance record for a deployment method.
"""

from typing import List


class DeploymentMetrics:
    def __init__(self):
        self.coverage_ratio = 0.0        # mean coverage after the event starts
        self.avg_delay = 0.0             # mean end-to-end delay of completed tasks (s)
        self.success_rate = 0.0          # tasks meeting deadline / all generated
        self.throughput = 0.0            # successful tasks per second
        self.uncovered_tasks = 0         # tasks lost because the user had no UAV in range

        # Physical flight metrics
        self.total_distance_flown = 0.0  # meters
        self.total_energy_consumed = 0.0 # Joules (flight propulsion)
        self.num_relocations = 0         # Number of times the swarm adopted a new plan

        # Time series (per slot) for the coverage-over-time figure
        self.coverage_history: List[float] = []

    def record_flight(self, distance: float, energy_per_m: float) -> None:
        """Records physical UAV movement (energy from the Phase 1 power model)."""
        self.total_distance_flown += distance
        self.total_energy_consumed += distance * energy_per_m

    def record_coverage(self, ratio: float) -> None:
        self.coverage_history.append(ratio)
