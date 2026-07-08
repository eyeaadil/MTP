"""
Twin Metrics
============
Evaluation metrics for Digital Twin accuracy.

Steps 9-11, 15:
    - Synchronization Error: |Real - Twin| per field
    - State Consistency Score: % of fields within tolerance
    - Synchronization Latency: time to update twin
    - Validation: assertion-style checks
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass, field

from digital_twin.twin_state import TwinNetworkState


@dataclass
class SyncErrorResult:
    """Synchronization error metrics for one snapshot."""
    timestamp: int
    cpu_errors: List[float] = field(default_factory=list)
    queue_errors: List[float] = field(default_factory=list)
    load_errors: List[float] = field(default_factory=list)
    avg_cpu_error: float = 0.0
    avg_queue_error: float = 0.0
    avg_load_error: float = 0.0
    consistency_score: float = 100.0


class TwinMetrics:
    """Computes and stores Digital Twin evaluation metrics."""

    def __init__(self, tolerance: float = 0.05):
        self.tolerance = tolerance
        self.error_history: List[SyncErrorResult] = []

    def compute_sync_error(
        self,
        real_uavs: List,
        twin_state: TwinNetworkState,
        elapsed_time: float,
    ) -> SyncErrorResult:
        """
        Compute |Real - Twin| error for all UAV fields.

        Args:
            real_uavs: list of real UAV objects.
            twin_state: the twin snapshot to validate.
            elapsed_time: total elapsed simulation time.

        Returns:
            SyncErrorResult with per-field errors.
        """
        cpu_errors = []
        queue_errors = []
        load_errors = []
        fields_checked = 0
        fields_within_tol = 0

        for real_uav in real_uavs:
            # Find matching twin UAV
            twin_uav = None
            for tu in twin_state.uavs:
                if tu.uav_id == real_uav.uav_id:
                    twin_uav = tu
                    break

            if twin_uav is None:
                continue

            # CPU usage error
            real_cpu = 0.0
            if elapsed_time > 0:
                real_cpu = min(real_uav.total_cpu_time / elapsed_time, 1.0)
            cpu_err = abs(real_cpu - twin_uav.cpu_usage)
            cpu_errors.append(cpu_err)
            fields_checked += 1
            if cpu_err <= self.tolerance:
                fields_within_tol += 1

            # Queue length error (queue is cleared each slot, so both should be 0 after processing)
            q_err = abs(len(real_uav.task_queue) - twin_uav.queue_length)
            queue_errors.append(q_err)
            fields_checked += 1
            if q_err <= self.tolerance:
                fields_within_tol += 1

            # Total processed error
            l_err = abs(real_uav.total_processed - twin_uav.total_processed)
            load_errors.append(l_err)
            fields_checked += 1
            if l_err <= self.tolerance:
                fields_within_tol += 1

        consistency = (fields_within_tol / fields_checked * 100.0
                       if fields_checked > 0 else 100.0)

        result = SyncErrorResult(
            timestamp=twin_state.timestamp,
            cpu_errors=cpu_errors,
            queue_errors=queue_errors,
            load_errors=load_errors,
            avg_cpu_error=float(np.mean(cpu_errors)) if cpu_errors else 0.0,
            avg_queue_error=float(np.mean(queue_errors)) if queue_errors else 0.0,
            avg_load_error=float(np.mean(load_errors)) if load_errors else 0.0,
            consistency_score=consistency,
        )

        self.error_history.append(result)
        return result

    def get_overall_consistency(self) -> float:
        """Average consistency score across all snapshots."""
        if not self.error_history:
            return 100.0
        return float(np.mean([e.consistency_score for e in self.error_history]))

    def get_overall_cpu_error(self) -> float:
        """Average CPU sync error across all snapshots."""
        if not self.error_history:
            return 0.0
        return float(np.mean([e.avg_cpu_error for e in self.error_history]))

    def validate(self, real_uavs: List, twin_state: TwinNetworkState,
                 elapsed_time: float) -> Tuple[bool, List[str]]:
        """
        Validate twin accuracy with assertion-style checks (Step 15).

        Returns:
            (passed, messages) — True if all checks pass.
        """
        messages = []
        passed = True
        tol = self.tolerance

        for real_uav in real_uavs:
            twin_uav = None
            for tu in twin_state.uavs:
                if tu.uav_id == real_uav.uav_id:
                    twin_uav = tu
                    break

            if twin_uav is None:
                messages.append(f"FAIL: UAV {real_uav.uav_id} not found in twin")
                passed = False
                continue

            # Check total processed
            if twin_uav.total_processed != real_uav.total_processed:
                messages.append(
                    f"FAIL: UAV {real_uav.uav_id} processed: "
                    f"real={real_uav.total_processed}, twin={twin_uav.total_processed}"
                )
                passed = False

            # Check CPU usage
            real_cpu = 0.0
            if elapsed_time > 0:
                real_cpu = min(real_uav.total_cpu_time / elapsed_time, 1.0)
            if abs(real_cpu - twin_uav.cpu_usage) > tol:
                messages.append(
                    f"FAIL: UAV {real_uav.uav_id} CPU: "
                    f"real={real_cpu:.6f}, twin={twin_uav.cpu_usage:.6f}"
                )
                passed = False

        if passed:
            messages.append("PASS: All twin validations passed")

        return passed, messages

    def summary(self, sync_latencies: List[float]) -> str:
        """Return a formatted summary of twin metrics."""
        avg_consistency = self.get_overall_consistency()
        avg_cpu_err = self.get_overall_cpu_error()
        avg_latency = (sum(sync_latencies) / len(sync_latencies) * 1000
                       if sync_latencies else 0.0)

        return (
            f"\n  ┌──────────────────────────────────────────┐\n"
            f"  │  DIGITAL TWIN METRICS                    │\n"
            f"  ├──────────────────────────────────────────┤\n"
            f"  │  Consistency Score:  {avg_consistency:>8.2f} %           │\n"
            f"  │  Avg CPU Error:      {avg_cpu_err:>8.6f}             │\n"
            f"  │  Avg Sync Latency:   {avg_latency:>8.3f} ms          │\n"
            f"  │  Total Syncs:        {len(self.error_history):>8d}             │\n"
            f"  └──────────────────────────────────────────┘"
        )
