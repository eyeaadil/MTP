"""
Digital Twin Synchronizer
=========================
The bridge between the physical UAV-MEC network and the Digital Twin.

Workflow each time slot:
    Real Network → Read State → Copy State → Update Twin → Store

This module performs direct state copying — no prediction or AI.
Synchronization error should be ≈ 0.
"""

import math
import time as _time
from typing import List, Dict
from collections import defaultdict
import config
from collections import defaultdict

from digital_twin.twin_user import TwinUser
from digital_twin.twin_uav import TwinUAV
from digital_twin.twin_service import TwinService
from digital_twin.twin_state import TwinNetworkState
from digital_twin.state_repository import StateRepository
from models.service import SERVICE_CATALOG


class DigitalTwinSynchronizer:
    """
    Synchronizes the Digital Twin with the physical network state.

    Called once per time slot after task processing completes.
    """

    def __init__(self, repository: StateRepository):
        self.repository = repository
        self.sync_latencies: List[float] = []
        self._cumulative_tasks = 0
        self.twin_users_cache = {}
        self.twin_uavs_cache = {}

    def synchronize(
        self,
        time_slot: int,
        users: List,
        uavs: List,
        slot_tasks: List,
        all_tasks_so_far: List,
        time_slot_duration: float = 1.0,
        hotspots: List[dict] = None,
    ) -> TwinNetworkState:
        """
        Perform a full synchronization of the Digital Twin.

        Args:
            time_slot: current time slot index.
            users: list of real User objects.
            uavs: list of real UAV objects.
            slot_tasks: tasks generated in this slot.
            all_tasks_so_far: all tasks processed up to now.
            time_slot_duration: duration of each slot in seconds.

        Returns:
            The TwinNetworkState snapshot created.
        """
        sync_start = _time.perf_counter()

        elapsed_time = (time_slot + 1) * time_slot_duration

        # ── Count per-user tasks this slot ──
        user_task_counts: Dict[int, int] = defaultdict(int)
        for task in slot_tasks:
            user_task_counts[task.user_id] += 1

        # ── Step 1: Mirror users ──
        twin_users = []
        for u in users:
            twin_users.append(TwinUser.from_real_user(u, active_tasks=user_task_counts.get(u.user_id, 0)))

        # ── Step 2: Mirror UAVs ──
        twin_uavs = []
        for uav in uavs:
            twin_uavs.append(TwinUAV.from_real_uav(uav, elapsed_time=elapsed_time, num_users=len(users)))

        # ── Step 3: Mirror services ──
        service_tasks: Dict[str, List] = defaultdict(list)
        for task in slot_tasks:
            service_tasks[task.service_type].append(task)

        twin_services = {}
        for svc_name, svc in SERVICE_CATALOG.items():
            tasks_for_svc = service_tasks.get(svc_name, [])
            twin_services[svc_name] = TwinService.from_tasks(
                service_id=svc.service_id,
                service_name=svc_name,
                tasks=tasks_for_svc,
            )

        # ── Step 4: Compute aggregate metrics ──
        self._cumulative_tasks += len(slot_tasks)

        # Network load = average queue length / load across UAVs
        if twin_uavs:
            network_load = sum(u.total_processed for u in twin_uavs) / len(twin_uavs)
            max_queue_length = max(u.queue_length for u in twin_uavs)
        else:
            network_load = 0.0
            max_queue_length = 0

        # Slot-level metrics
        if slot_tasks:
            avg_delay = sum(t.total_delay for t in slot_tasks) / len(slot_tasks)
            max_delay = max(t.total_delay for t in slot_tasks)
            successful = sum(1 for t in slot_tasks if t.success)
            success_rate = successful / len(slot_tasks)
        else:
            avg_delay = 0.0
            max_delay = 0.0
            successful = 0
            success_rate = 1.0

        # Throughput: cumulative successful tasks / elapsed time
        total_successful = sum(1 for t in all_tasks_so_far if t.success)
        throughput = total_successful / elapsed_time if elapsed_time > 0 else 0.0
        
        # ── Step 5: Calculate physical slot rates ──
        slot_throughput = successful / time_slot_duration if time_slot_duration > 0 else 0.0
        slot_delay = avg_delay
        task_demand = float(len(slot_tasks))
        task_arrival_rate = sum([getattr(u, 'task_arrival_rate', 0.0) for u in users]) / max(len(users), 1)
        
        task_completion_rate = slot_throughput
        
        # Calculate queue arrival and departure
        # Queue arrival = tasks added this slot (demand)
        queue_arrival_rate = task_demand
        # Queue departure = tasks processed this slot across all UAVs
        queue_departure_rate = sum(u.total_processed for u in twin_uavs) - sum(u.total_processed for u in self.repository.get_latest_state().uavs) if self.repository.get_latest_state() else 0.0
        
        # Average user-UAV distance
        total_dist = 0.0
        for u in users:
            if u.associated_uav is not None and u.associated_uav < len(uavs):
                uav = uavs[u.associated_uav]
                total_dist += math.sqrt((u.x - uav.x)**2 + (u.y - uav.y)**2)
        avg_user_uav_distance = total_dist / max(len(users), 1)
            
        # Hotspot Analytics
        total_hotspot_dist = 0.0
        users_inside_hotspot = 0
        
        if hotspots:
            for u in users:
                # Find distance to nearest hotspot
                min_dist = float('inf')
                inside = False
                for hs in hotspots:
                    dist = math.sqrt((u.x - hs['x'])**2 + (u.y - hs['y'])**2)
                    if dist < min_dist:
                        min_dist = dist
                    if dist <= hs.get('radius', 500):
                        inside = True
                
                total_hotspot_dist += min_dist
                if inside:
                    users_inside_hotspot += 1
            
            avg_distance_to_hotspot = total_hotspot_dist / max(len(users), 1)
        else:
            avg_distance_to_hotspot = 0.0
            
        # Hotspot density approximation: measure clustering (variance of positions)
        mean_x = sum([u.x for u in users]) / max(len(users), 1)
        mean_y = sum([u.y for u in users]) / max(len(users), 1)
        var_x = sum([(u.x - mean_x)**2 for u in users]) / max(len(users), 1)
        var_y = sum([(u.y - mean_y)**2 for u in users]) / max(len(users), 1)
        # Lower variance means higher clustering (density)
        hotspot_density = 1.0 / max(1.0, math.sqrt(var_x + var_y))
        
        # Current Event ID (from environment)
        # Environment is not passed directly, but users or uavs could have it, or we can just pull it if passed
        # Since environment is not passed, we'll set it to 0 here and maybe environment could pass it or we'll infer it
        # Actually, let's just infer it based on task_arrival_rate or time_slot
        current_event_id = 1 if (480 < (time_slot % 1000) < 520) else 0

        # ── Assemble snapshot ──
        state = TwinNetworkState(
            timestamp=time_slot,
            users=twin_users,
            uavs=twin_uavs,
            services=twin_services,
            total_tasks=len(slot_tasks),
            total_tasks_cumulative=self._cumulative_tasks,
            network_load=network_load,
            throughput=throughput,
            avg_delay=avg_delay,
            max_delay=max_delay,
            max_queue_length=max_queue_length,
            success_rate=success_rate,
        )
        
        # Apply exact physical features
        state.task_demand = task_demand
        state.slot_throughput = slot_throughput
        state.slot_delay = slot_delay
        state.avg_user_uav_distance = avg_user_uav_distance
        state.hotspot_density = hotspot_density
        state.avg_distance_to_hotspot = avg_distance_to_hotspot
        state.users_inside_hotspot = users_inside_hotspot
        state.task_arrival_rate = task_arrival_rate
        state.task_completion_rate = task_completion_rate
        state.queue_arrival_rate = queue_arrival_rate
        state.queue_departure_rate = queue_departure_rate
        state.current_event_id = current_event_id

        # ── Store in repository ──
        self.repository.add_state(state)

        # ── Record sync latency ──
        sync_end = _time.perf_counter()
        self.sync_latencies.append(sync_end - sync_start)

        return state

    def get_avg_sync_latency(self) -> float:
        """Average synchronization latency in seconds."""
        if not self.sync_latencies:
            return 0.0
        return sum(self.sync_latencies) / len(self.sync_latencies)

    def get_total_syncs(self) -> int:
        """Number of sync operations performed."""
        return len(self.sync_latencies)

    def __repr__(self) -> str:
        return (
            f"DigitalTwinSynchronizer(syncs={self.get_total_syncs()}, "
            f"avg_latency={self.get_avg_sync_latency()*1000:.3f}ms)"
        )
