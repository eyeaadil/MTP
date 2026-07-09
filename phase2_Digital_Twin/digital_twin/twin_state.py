"""
Twin Network State
==================
Complete snapshot of the entire UAV-MEC network at a single time slot.

This is the most important Digital Twin object — it captures the full
state of all users, UAVs, services, and aggregate metrics at one
point in time.

Example:
    State #50: All Users + All UAVs + All Services + Metrics
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np


@dataclass
class TwinNetworkState:
    """
    A complete snapshot of the UAV-MEC network at a single time slot.

    This is the fundamental unit of the Digital Twin's memory.
    The State Repository stores a sequence of these snapshots,
    forming the historical record of the network.
    """

    timestamp: int                              # time slot index

    # ── Entity snapshots ──
    users: List = field(default_factory=list)    # List[TwinUser]
    uavs: List = field(default_factory=list)     # List[TwinUAV]
    services: Dict = field(default_factory=dict) # Dict[str, TwinService]

    # ── Aggregate metrics (Legacy) ──
    total_tasks: int = 0                # tasks generated this slot
    total_tasks_cumulative: int = 0     # tasks generated so far (all slots)
    network_load: float = 0.0           # average UAV load
    throughput: float = 0.0             # successful tasks per second (cumulative)
    avg_delay: float = 0.0              # average delay this slot
    success_rate: float = 0.0           # success rate this slot
    
    # ── Dynamic Slot Metrics (Phase 3 LSTF) ──
    slot_task_demand: float = 0.0
    slot_throughput: float = 0.0
    slot_delay: float = 0.0
    max_delay: float = 0.0
    max_queue_length: int = 0
    avg_user_uav_distance: float = 0.0
    hotspot_density: float = 0.0
    avg_distance_to_hotspot: float = 0.0
    users_inside_hotspot: int = 0
    # ── Specific Rates for Informer ──
    task_demand: float = 0.0
    task_arrival_rate: float = 0.0
    task_completion_rate: float = 0.0
    queue_arrival_rate: float = 0.0
    queue_departure_rate: float = 0.0
    
    # ── Event Context ──
    current_event_id: int = 0

    # ── Phase 3: Future State Prediction ──
    future_state: Optional[dict] = None # Predicted future state

    # ── Phase 4: Future Scenario Generation ──
    scenarios: Optional[List] = None    # List[Scenario]

    # ── Phase 5: Predictive Cooperative Caching ──
    cache_plan: Optional[Dict[int, List[str]]] = None # uav_id -> list of service names

    # ── Phase 6: Predictive Service Migration ──
    migration_plan: Optional[Dict[str, Tuple[int, int]]] = None # service_name -> (from_uav, to_uav)

    # ── Phase 7: Predictive UAV Deployment ──
    deployment_plan: Optional[Dict[int, Tuple[float, float]]] = None # uav_id -> (target_x, target_y)

    def to_dict(self) -> dict:
        """Full serialization to nested dictionary (for JSON export)."""
        return {
            "timestamp": self.timestamp,
            "total_tasks": self.total_tasks,
            "total_tasks_cumulative": self.total_tasks_cumulative,
            "network_load": round(self.network_load, 4),
            "throughput": round(self.throughput, 4),
            "avg_delay": round(self.avg_delay, 6),
            "success_rate": round(self.success_rate, 6),
            "user_states": [u.to_dict() for u in self.users],
            "uav_states": [u.to_dict() for u in self.uavs],
            "service_states": {
                name: svc.to_dict()
                for name, svc in self.services.items()
            },
            "dynamic_metrics": {
                "slot_task_demand": self.slot_task_demand,
                "slot_throughput": self.slot_throughput,
                "slot_delay": self.slot_delay,
                "max_delay": self.max_delay,
                "max_queue_length": self.max_queue_length,
                "avg_user_uav_distance": self.avg_user_uav_distance,
                "hotspot_density": self.hotspot_density,
                "avg_distance_to_hotspot": self.avg_distance_to_hotspot,
                "users_inside_hotspot": self.users_inside_hotspot,
                "task_demand": self.task_demand,
                "task_arrival_rate": self.task_arrival_rate,
                "task_completion_rate": self.task_completion_rate,
                "queue_arrival_rate": self.queue_arrival_rate,
                "queue_departure_rate": self.queue_departure_rate,
                "current_event_id": self.current_event_id,
            },
            "future_state": self.future_state,
            "scenarios": [s.to_dict() for s in self.scenarios] if self.scenarios else None,
            "cache_plan": self.cache_plan,
            "migration_plan": self.migration_plan,
            "deployment_plan": self.deployment_plan
        }

    def to_csv_row(self) -> dict:
        """
        Flat serialization for CSV export.

        Columns:
            timestamp, total_tasks, throughput, avg_delay, success_rate,
            network_load, cpu_usage_uav0..N, bandwidth_usage_uav0..N,
            queue_length_uav0..N, energy_usage_uav0..N
        """
        row = {
            "timestamp": self.timestamp,
            "total_tasks": self.total_tasks,
            "total_tasks_cumulative": self.total_tasks_cumulative,
            "throughput": round(self.throughput, 4),
            "avg_delay": round(self.avg_delay, 6),
            "success_rate": round(self.success_rate, 6),
            "network_load": round(self.network_load, 4),

            # New dynamic metrics
            "task_demand": round(self.task_demand, 4),
            "task_arrival_rate": round(self.task_arrival_rate, 4),
            "task_completion_rate": round(self.task_completion_rate, 4),
            "queue_arrival_rate": round(self.queue_arrival_rate, 4),
            "queue_departure_rate": round(self.queue_departure_rate, 4),
            "current_event_id": self.current_event_id,

            # ── Physical/spatial drivers (populated by the synchronizer) ──
            # These physically drive communication delay (path loss ∝ distance)
            # and demand hotspots. Previously computed but never serialized, so
            # the forecast models could not see them — exposing them here.
            "avg_user_uav_distance": round(self.avg_user_uav_distance, 4),
            "hotspot_density": round(self.hotspot_density, 6),
            "avg_distance_to_hotspot": round(self.avg_distance_to_hotspot, 4),
            "users_inside_hotspot": self.users_inside_hotspot,
            "max_delay": round(self.max_delay, 6),
            "max_queue_length": self.max_queue_length,
        }
        
        # Calculate 5x5 spatial grid density for users
        grid = [0] * 25
        for u in self.users:
            gx = int(min(getattr(u, 'x', 0) // 1000, 4))
            gy = int(min(getattr(u, 'y', 0) // 1000, 4))
            grid_idx = gy * 5 + gx
            grid[grid_idx] += 1
            
        for i, density in enumerate(grid):
            row[f"grid_zone_{i}_density"] = density

        # Per-UAV columns
        for uav in self.uavs:
            uid = uav.uav_id
            row[f"cpu_usage_uav{uid}"] = round(uav.cpu_usage, 6)
            row[f"bandwidth_usage_uav{uid}"] = round(uav.bandwidth_usage, 6)
            row[f"queue_length_uav{uid}"] = uav.queue_length
            row[f"comm_queue_length_uav{uid}"] = getattr(uav, 'comm_queue_length', 0)
            row[f"energy_usage_uav{uid}"] = round(uav.energy_usage, 4)
            
            # Slot level uav columns
            row[f"slot_cpu_uav{uid}"] = round(getattr(uav, 'slot_cpu_usage', 0.0), 6)
            row[f"slot_bandwidth_uav{uid}"] = round(getattr(uav, 'slot_bandwidth_usage', 0.0), 6)
            row[f"slot_queue_uav{uid}"] = getattr(uav, 'slot_queue_length', 0)
            row[f"slot_energy_uav{uid}"] = round(getattr(uav, 'slot_energy_usage', 0.0), 4)
            row[f"remaining_battery_uav{uid}"] = round(getattr(uav, 'remaining_battery', 100000.0), 4)
            
            # Energy breakdown
            row[f"hover_energy_uav{uid}"] = round(getattr(uav, 'hover_energy', 0.0), 4)
            row[f"flight_energy_uav{uid}"] = round(getattr(uav, 'flight_energy', 0.0), 4)
            row[f"comm_energy_uav{uid}"] = round(getattr(uav, 'comm_energy', 0.0), 4)
            row[f"compute_energy_uav{uid}"] = round(getattr(uav, 'compute_energy', 0.0), 4)
            
            # UAV Mobility
            row[f"x_uav{uid}"] = round(getattr(uav, 'x', 0.0), 2)
            row[f"y_uav{uid}"] = round(getattr(uav, 'y', 0.0), 2)
            row[f"z_uav{uid}"] = round(getattr(uav, 'z', 0.0), 2)
            row[f"prev_x_uav{uid}"] = round(getattr(uav, 'prev_x', 0.0), 2)
            row[f"prev_y_uav{uid}"] = round(getattr(uav, 'prev_y', 0.0), 2)
            row[f"vx_uav{uid}"] = round(getattr(uav, 'vx', 0.0), 2)
            row[f"vy_uav{uid}"] = round(getattr(uav, 'vy', 0.0), 2)

        # Per-service columns
        for name, svc in self.services.items():
            row[f"service_{name}_requests"] = svc.request_count
            row[f"service_{name}_avg_delay"] = round(svc.avg_delay, 6)

        return row

    def get_rl_observation_vector(self) -> np.ndarray:
        """
        Extracts a fixed-size continuous array of the Twin State for RL agents.
        
        Returns:
            np.ndarray: A 1D normalized feature vector representing the state.
        """
        obs = []
        
        # Scalar metrics (6 features)
        obs.extend([
            self.network_load,
            self.task_demand,
            self.slot_throughput,
            self.avg_user_uav_distance,
            self.hotspot_density,
            float(self.current_event_id)
        ])
        
        # UAV states (e.g., 4 UAVs * 3 features = 12 features)
        # Pad or slice to 4 UAVs to ensure fixed size just in case
        for i in range(4):
            if i < len(self.uavs):
                uav = self.uavs[i]
                obs.extend([
                    getattr(uav, 'cpu_usage', 0.0),
                    getattr(uav, 'queue_length', 0.0),
                    getattr(uav, 'slot_cpu_usage', 0.0)
                ])
            else:
                obs.extend([0.0, 0.0, 0.0])
            
        # 5x5 Spatial Grid (25 features)
        grid = [0.0] * 25
        for u in self.users:
            gx = int(min(getattr(u, 'x', 0) // 1000, 4))
            gy = int(min(getattr(u, 'y', 0) // 1000, 4))
            grid_idx = gy * 5 + gx
            grid[grid_idx] += 1.0
            
        # Normalize grid density
        total_users = max(len(self.users), 1)
        grid = [count / total_users for count in grid]
        
        obs.extend(grid)
        
        # Total fixed size: 6 + 12 + 25 = 43 dimensions
        return np.array(obs, dtype=np.float32)

    def __repr__(self) -> str:
        s = (f"TwinNetworkState(t={self.timestamp}, "
             f"tasks={self.total_tasks}, "
             f"load={self.network_load:.2f}, "
             f"delay={self.avg_delay:.4f}s, "
             f"success={self.success_rate*100:.1f}%)")
        if self.future_state:
            s += " [Has Future Prediction]"
        if self.scenarios:
            s += f" [{len(self.scenarios)} Scenarios]"
        if self.cache_plan:
            s += " [Has Cache Plan]"
        if self.migration_plan:
            s += f" [{len(self.migration_plan)} Migrations Planned]"
        if self.deployment_plan:
            s += f" [Deployment Plan Generated]"
        return s
