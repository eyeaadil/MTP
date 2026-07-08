"""
Metrics Collection
==================
Computes performance metrics from simulation results.

Metrics:
    - Average delay
    - Task success rate / failure rate
    - Throughput (tasks per second)
    - Per-UAV load (tasks processed)
    - Per-UAV CPU utilization
    - Load balance (std deviation of UAV loads)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class MetricsResult:
    """Container for all computed metrics for one simulation run."""

    num_users: int
    total_tasks: int
    successful_tasks: int
    failed_tasks: int

    avg_delay: float                  # seconds
    success_rate: float               # fraction [0, 1]
    failure_rate: float               # fraction [0, 1]
    throughput: float                 # tasks per second

    uav_loads: Dict[int, int] = field(default_factory=dict)         # tasks per UAV
    uav_cpu_utilizations: Dict[int, float] = field(default_factory=dict)  # fraction per UAV
    load_balance_std: float = 0.0     # std dev of UAV loads
    
    # Time-series data
    queue_history: List[int] = field(default_factory=list)
    cpu_history: List[float] = field(default_factory=list)

    def summary(self) -> str:
        """Return a formatted summary string."""
        lines = [
            f"\n  ┌──────────────────────────────────────────┐",
            f"  │  METRICS — {self.num_users} Users                    │",
            f"  ├──────────────────────────────────────────┤",
            f"  │  Total Tasks:       {self.total_tasks:>8d}             │",
            f"  │  Successful:        {self.successful_tasks:>8d}             │",
            f"  │  Failed:            {self.failed_tasks:>8d}             │",
            f"  │  Avg Delay:         {self.avg_delay:>8.4f} sec         │",
            f"  │  Success Rate:      {self.success_rate*100:>8.2f} %           │",
            f"  │  Failure Rate:      {self.failure_rate*100:>8.2f} %           │",
            f"  │  Throughput:        {self.throughput:>8.2f} tasks/sec   │",
            f"  │  Load Balance Std:  {self.load_balance_std:>8.2f}             │",
            f"  ├──────────────────────────────────────────┤",
            f"  │  UAV Loads:                              │",
        ]
        for uav_id, load in sorted(self.uav_loads.items()):
            util = self.uav_cpu_utilizations.get(uav_id, 0.0) * 100
            lines.append(
                f"  │    UAV {uav_id}: {load:>6d} tasks, "
                f"CPU {util:>5.1f}%            │"
            )
        lines.append(f"  └──────────────────────────────────────────┘")
        return "\n".join(lines)

    def to_csv_row(self) -> dict:
        """Return a dictionary for CSV export."""
        return {
            "Users": self.num_users,
            "Total_Tasks": self.total_tasks,
            "Successful_Tasks": self.successful_tasks,
            "Failed_Tasks": self.failed_tasks,
            "Avg_Delay": round(self.avg_delay, 6),
            "Success_Rate": round(self.success_rate, 6),
            "Failure_Rate": round(self.failure_rate, 6),
            "Throughput": round(self.throughput, 4),
            "Load_Balance_Std": round(self.load_balance_std, 4),
        }


class MetricsCollector:
    """Collects and computes metrics from simulation task results."""

    @staticmethod
    def compute(
        tasks: List,
        uav_loads: Dict[int, int],
        uav_cpu_utils: Dict[int, float],
        num_users: int,
        total_time: float,
        queue_history: List[int] = None,
        cpu_history: List[float] = None,
    ) -> MetricsResult:
        """
        Compute all metrics from a completed simulation run.

        Args:
            tasks: list of Task objects with computed delays.
            uav_loads: dict mapping UAV ID → total tasks processed.
            uav_cpu_utils: dict mapping UAV ID → CPU utilization ratio.
            num_users: number of users in this run.
            total_time: total simulation time in seconds.

        Returns:
            MetricsResult with all computed metrics.
        """
        total_tasks = len(tasks)

        if total_tasks == 0:
            return MetricsResult(
                num_users=num_users,
                total_tasks=0,
                successful_tasks=0,
                failed_tasks=0,
                avg_delay=0.0,
                success_rate=0.0,
                failure_rate=0.0,
                throughput=0.0,
                uav_loads=uav_loads,
                uav_cpu_utilizations=uav_cpu_utils,
                load_balance_std=0.0,
                queue_history=queue_history or [],
                cpu_history=cpu_history or []
            )

        # Success / failure
        successful = sum(1 for t in tasks if t.success)
        failed = total_tasks - successful
        success_rate = successful / total_tasks if total_tasks > 0 else 0.0
        failure_rate = failed / total_tasks if total_tasks > 0 else 0.0

        # Delays
        delays = [t.total_delay for t in tasks]
        avg_delay = float(np.mean(delays)) if delays else 0.0

        # Success / failure
        successful = sum(1 for t in tasks if t.success)
        failed = total_tasks - successful
        success_rate = successful / total_tasks
        failure_rate = failed / total_tasks

        # Throughput
        throughput = successful / total_time if total_time > 0 else 0.0

        # Load balance
        loads = list(uav_loads.values())
        load_balance_std = float(np.std(loads)) if len(loads) > 1 else 0.0

        return MetricsResult(
            num_users=num_users,
            total_tasks=total_tasks,
            successful_tasks=successful,
            failed_tasks=failed,
            avg_delay=avg_delay,
            success_rate=success_rate,
            failure_rate=failure_rate,
            throughput=throughput,
            uav_loads=uav_loads,
            uav_cpu_utilizations=uav_cpu_utils,
            load_balance_std=load_balance_std,
            queue_history=queue_history or [],
            cpu_history=cpu_history or []
        )
