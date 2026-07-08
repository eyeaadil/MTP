"""
MEC Service Definitions
=======================
Five MEC service types with their resource requirements.
"""

from dataclasses import dataclass


@dataclass
class Service:
    """Represents a MEC service type with its resource requirements."""

    service_id: int
    name: str
    cpu_requirement: float      # CPU cycles required
    memory_requirement: float   # MB
    storage_requirement: float  # MB
    bandwidth_requirement: float  # Mbps

    def __repr__(self) -> str:
        return (
            f"Service(id={self.service_id}, name='{self.name}', "
            f"cpu={self.cpu_requirement:.1e} cycles, "
            f"mem={self.memory_requirement} MB, "
            f"bw={self.bandwidth_requirement} Mbps)"
        )


import random
import numpy as np

# ─── Service Catalog ────────────────────────────────────────────────────────

SERVICE_CATALOG = {}
# Generate 100 services to create realistic cache contention
random.seed(42) # Deterministic generation
np.random.seed(42)
for i in range(100):
    name = f"Service_{i}"
    # Pareto distribution: a=2.0 (shape), scaled to a minimum of 0.5e9
    shape, scale = 2.0, 0.5e9
    cpu_req = (np.random.pareto(shape) + 1) * scale
    cpu_requirement = min(cpu_req, 10.0e9) # Cap at 10e9

    SERVICE_CATALOG[name] = Service(
        service_id=i,
        name=name,
        cpu_requirement=cpu_requirement,
        memory_requirement=random.choice([128, 256, 512, 1024, 2048]),
        storage_requirement=random.uniform(50, 1000),
        bandwidth_requirement=random.uniform(1, 25)
    )

# Ordered list of service names for selection
SERVICE_NAMES = list(SERVICE_CATALOG.keys())
