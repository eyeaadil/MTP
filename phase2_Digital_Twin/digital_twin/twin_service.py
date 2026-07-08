"""
Twin Service
============
Virtual mirror of MEC service behavior.

Tracks per-service statistics aggregated from task data:
request count, average delay, CPU usage, and bandwidth usage.

Example:
    AR Service — 120 requests this slot
    Twin records: 120 requests
"""

from dataclasses import dataclass
from typing import List


@dataclass
class TwinService:
    """Virtual representation of a MEC service's usage statistics."""

    service_id: int
    name: str
    request_count: int = 0          # number of requests for this service
    avg_delay: float = 0.0          # average task delay (seconds)
    cpu_usage: float = 0.0          # total CPU cycles consumed
    bandwidth_usage: float = 0.0    # total bits uploaded

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "service_id": self.service_id,
            "name": self.name,
            "request_count": self.request_count,
            "avg_delay": round(self.avg_delay, 6),
            "cpu_usage": round(self.cpu_usage, 2),
            "bandwidth_usage": round(self.bandwidth_usage, 2),
        }

    @classmethod
    def from_tasks(cls, service_id: int, service_name: str,
                   tasks: List) -> "TwinService":
        """
        Create a TwinService by aggregating statistics from a list
        of Task objects that belong to this service type.

        Args:
            service_id: the service's numeric ID.
            service_name: the service's name string.
            tasks: list of Task objects for this service type.

        Returns:
            TwinService with aggregated statistics.
        """
        count = len(tasks)

        if count == 0:
            return cls(
                service_id=service_id,
                name=service_name,
                request_count=0,
                avg_delay=0.0,
                cpu_usage=0.0,
                bandwidth_usage=0.0,
            )

        total_delay = sum(t.total_delay for t in tasks)
        total_cpu = sum(t.cpu_cycles for t in tasks)
        total_bw = sum(t.task_size for t in tasks)

        return cls(
            service_id=service_id,
            name=service_name,
            request_count=count,
            avg_delay=total_delay / count,
            cpu_usage=total_cpu,
            bandwidth_usage=total_bw,
        )

    def __repr__(self) -> str:
        return (
            f"TwinService('{self.name}', "
            f"requests={self.request_count}, "
            f"avg_delay={self.avg_delay:.4f}s)"
        )
