"""
Phase 1 — UAV-MEC Simulator Configuration
==========================================
All simulation constants and parameters.
"""

import math
import numpy as np
import random

# ─── Simulation Area ────────────────────────────────────────────────────────
AREA_X = 5000  # meters
AREA_Y = 5000  # meters

# ─── User Counts & Time ─────────────────────────────────────────────────────
# INCREASED: Push the network to its breaking point
USER_COUNTS = [500, 1000, 1500, 2000]

# INCREASED: Give the AI enough data to train (TimeMixer needs 96-slot windows)
SIMULATION_TIME = 250        # slots per run
TIME_SLOT_DURATION = 1.0     # seconds
RANDOM_SEED = 42

# ─── UAV Configuration ──────────────────────────────────────────────────────
NUM_UAVS = 4                # Configurable: 4–8
UAV_ALTITUDE = 100          # meters
COVERAGE_RADIUS = 1000      # meters

# 1. Powerful CPUs (Must be fast enough to finish ~20 tasks/sec so avg_delay doesn't record 0.0)
UAV_CPU_CAPACITIES_GHZ = [40.0, 45.0, 38.0, 50.0, 40.0, 45.0, 38.0, 50.0] 

# 2. Fast Bandwidth (Prevents tasks getting stuck in the air)
BANDWIDTH = 100e6             # 100 MHz
MAX_BANDWIDTH_PER_SLOT = 1000e6 

def generate_uav_positions(num_uavs: int, area_x: float, area_y: float, altitude: float) -> list:
    """Generates evenly spaced grid positions for UAVs."""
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

UAV_POSITIONS = generate_uav_positions(NUM_UAVS, AREA_X, AREA_Y, UAV_ALTITUDE)

# ─── Communication Model ────────────────────────────────────────────────────
TRANSMIT_POWER = 1.0        # Watts  (30 dBm)
CHANNEL_GAIN_REF = 1e-3     # reference channel gain at 1m
PATH_LOSS_EXPONENT = 2.0    # free-space
NOISE_POWER = 1e-10         # Watts  (-70 dBm)

# ─── Task Generation ────────────────────────────────────────────────────────
# Moderate Traffic Spikes
def get_dynamic_arrival_rate(current_slot: int, period: float = 240.0) -> float:
    """Calculates arrival rate based on daily trends and specific event spikes."""
    base_rate = 0.05
    
    # The Trend (Sine wave for daily rush hours)
    time_wave = math.sin(2 * math.pi * current_slot / period)
    seasonal_component = 0.15 * max(0, time_wave) 
    
    # The Event (Sudden burst of traffic between slots 480 and 520)
    event_spike = 0.0
    if 480 <= (current_slot % 1000) <= 520:
        event_spike = 0.35 
        
    # The Noise (Random jitter)
    random_jitter = random.uniform(-0.02, 0.02)
    
    final_rate = base_rate + seasonal_component + event_spike + random_jitter
    return max(0.01, min(1.0, final_rate))

TASK_SIZE_MIN = 0.1e6 * 8   # 0.1 MB in bits
TASK_SIZE_MAX = 2.0e6 * 8   # 2.0 MB in bits

# REMOVED THE CEILING: Forgiving Deadlines to allow queues to build physically
TASK_DEADLINE_MIN = 9999.0     
TASK_DEADLINE_MAX = 9999.0     

# ─── Battery Model ──────────────────────────────────────────────────────────
INITIAL_BATTERY = 1000.0    # Wh
HOVERING_POWER = 200.0      # W
COMMUNICATION_POWER = 10.0  # W
COMPUTATION_POWER_COEF = 1e-27  # W/(cycles/s)^3

# RESTORED OLD CONSTANTS FOR BACKWARD COMPATIBILITY WITH UAV MODEL
POWER_HOVER = 100.0         # Watts
POWER_FLIGHT = 150.0        # Watts
POWER_TX = 1.0              # Watts
ENERGY_PER_CYCLE = 1e-9     # Joules per CPU cycle computed
