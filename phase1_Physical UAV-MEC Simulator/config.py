"""
Phase 1 — UAV-MEC Simulator Configuration
==========================================
All simulation constants and parameters.

Aligned with the Phase 1 roadmap:
- SIMULATION_TIME = 100 time slots
- COVERAGE_RADIUS = 1000 m
- CPU_CAPACITY = 5 GHz
- BANDWIDTH = 20 MHz
- Shannon capacity with LoS-dominant air-to-ground channel
- FCFS queuing on both uplink and compute
"""

import math
import numpy as np

# ─── Simulation Area ────────────────────────────────────────────────────────
AREA_X = 5000  # meters
AREA_Y = 5000  # meters

# ─── User Counts (experiment variable) ──────────────────────────────────────
USER_COUNTS = [100, 200, 300, 500]

# ─── UAV Configuration ──────────────────────────────────────────────────────
NUM_UAVS = 4                # Configurable: 4–8
UAV_ALTITUDE = 100          # meters (configurable)
COVERAGE_RADIUS = 1000      # meters
UAV_CPU_CAPACITIES_GHZ = [8.0, 10.0, 12.0, 9.0, 8.0, 10.0, 12.0, 9.0] # heterogeneous CPUs
BANDWIDTH = 20e6            # Hz  (20 MHz, configurable)
MAX_BANDWIDTH_PER_SLOT = 150e6 # bits per slot capacity limit for communication bottleneck

# ─── Battery Model ──────────────────────────────────────────────────────────
INITIAL_BATTERY = 100000.0  # Joules (Total energy capacity)
POWER_HOVER = 100.0         # Watts (Power consumed while hovering)
POWER_FLIGHT = 150.0        # Watts (Power consumed while moving)
POWER_TX = 1.0              # Watts (Power consumed transmitting/receiving)
ENERGY_PER_CYCLE = 1e-9     # Joules per CPU cycle computed


def generate_uav_positions(num_uavs: int, area_x: float, area_y: float,
                           altitude: float) -> list:
    """
    Auto-generate UAV positions in a grid layout for any number of UAVs (4–8).

    Strategy:
        - Compute the best grid dimensions (rows × cols) that fit num_uavs.
        - Place UAVs at the center of each grid cell.
        - If num_uavs doesn't fill the grid perfectly, distribute evenly.

    Args:
        num_uavs: number of UAVs (4–8).
        area_x: width of the simulation area in meters.
        area_y: height of the simulation area in meters.
        altitude: UAV altitude in meters.

    Returns:
        List of (x, y, z) tuples.
    """
    # Determine best grid layout
    # For 4: 2×2, 5: 3×2 (drop 1), 6: 3×2, 7: 3×3 (drop 2), 8: 4×2
    cols = math.ceil(math.sqrt(num_uavs))
    rows = math.ceil(num_uavs / cols)

    positions = []
    cell_w = area_x / cols
    cell_h = area_y / rows

    for r in range(rows):
        for c in range(cols):
            if len(positions) >= num_uavs:
                break
            x = cell_w * (c + 0.5)
            y = cell_h * (r + 0.5)
            positions.append((x, y, altitude))

    return positions


# Auto-generated UAV positions — works for any NUM_UAVS from 4 to 8
UAV_POSITIONS = generate_uav_positions(NUM_UAVS, AREA_X, AREA_Y, UAV_ALTITUDE)

# ─── Communication Model ────────────────────────────────────────────────────
TRANSMIT_POWER = 1.0        # Watts  (30 dBm — typical UAV uplink)
CHANNEL_GAIN_REF = 1e-3     # reference channel gain at 1m (LoS-dominant A2G)
PATH_LOSS_EXPONENT = 2.0    # free-space (air-to-ground, LoS-dominant)
NOISE_POWER = 1e-10         # Watts  (thermal noise, -70 dBm)

# ─── Task Generation ────────────────────────────────────────────────────────
TASK_ARRIVAL_RATE = 0.06    # λ — average tasks per user per time slot (Poisson)
TASK_SIZE_MIN = 0.1e6 * 8   # 0.1 MB in bits  (800 Kbits)
TASK_SIZE_MAX = 2.0e6 * 8   # 2.0 MB in bits  (16 Mbits)
TASK_DEADLINE_MIN = 0.5     # seconds
TASK_DEADLINE_MAX = 15.0    # seconds

# ─── Simulation Time ────────────────────────────────────────────────────────
SIMULATION_TIME = 100       # number of time slots
TIME_SLOT_DURATION = 1.0    # seconds per time slot

# ─── Reproducibility ────────────────────────────────────────────────────────
RANDOM_SEED = 42
