"""
UAV Model
=========
Represents an Unmanned Aerial Vehicle equipped with a MEC server.

Queuing models:
    - Upload queue: tasks sharing the UAV's uplink accumulate
      upload delays (bandwidth contention).
    - Processing queue: FCFS — tasks arriving in the same time slot
      share the UAV's CPU with cumulative processing delays.
"""

from dataclasses import dataclass, field
from typing import List, Deque
from collections import deque
import math

import config
from config import BANDWIDTH, COVERAGE_RADIUS


@dataclass
class UAV:
    """A UAV with a MEC server that processes offloaded tasks."""

    uav_id: int
    x: float  # x-coordinate in meters
    y: float  # y-coordinate in meters
    z: float  # altitude in meters

    coverage_radius: float = COVERAGE_RADIUS
    cpu_capacity: float = 10.0 * 1e9    # cycles/sec (overridden by env)
    bandwidth: float = BANDWIDTH          # Hz
    
    # ── Interference State ──
    current_interference: float = 0.0
    current_sinr: float = 0.0

    # ── Runtime state ──
    upload_queue: Deque = field(default_factory=deque)    # tasks currently uploading
    comm_queue: Deque = field(default_factory=deque)      # tasks waiting to upload (bandwidth bottleneck)
    task_queue: Deque = field(default_factory=deque)      # tasks waiting to be processed (computation)
    current_load: int = 0                               # number of tasks in compute queue
    total_processed: int = 0                            # total tasks processed over simulation
    total_cpu_time: float = 0.0                         # total CPU time consumed (seconds)
    total_upload_time: float = 0.0                      # total uplink time consumed (seconds)
    _elapsed_slots: int = 0                             # number of time slots elapsed

    # ── Slot Metrics & Battery ──
    slot_cpu_time: float = 0.0
    slot_upload_time: float = 0.0
    slot_processed: int = 0
    slot_energy: float = 0.0
    remaining_battery: float = field(default_factory=lambda: config.INITIAL_BATTERY)

    # ── Upload Queue (bandwidth contention) ──────────────────────────────

    def enqueue_upload(self, task, base_upload_time: float) -> float:
        """
        Add a task to the upload queue and compute its effective upload
        delay including queuing behind prior tasks on the same uplink.

        The UAV has a single uplink channel. Tasks must wait for all
        prior uploads in this slot to complete before their own upload
        begins.

        Args:
            task: Task object.
            base_upload_time: the raw upload time for this task alone
                              (task_size / transmission_rate).

        Returns:
            Effective communication delay (cumulative upload time).
        """
        self.upload_queue.append(task)
        self.total_upload_time += base_upload_time

        # Effective delay = cumulative upload time so far in this slot
        return self.total_upload_time

    # ── Processing Queue (FCFS compute contention) ───────────────────────

    def add_task(self, task) -> None:
        """Add a task to the UAV's communication queue (must be uploaded first)."""
        self.comm_queue.append(task)
        
    def process_communications(self, time_slot: int) -> tuple:
        """
        Process the comm_queue up to MAX_BANDWIDTH_PER_SLOT.
        Tasks that finish uploading are moved to the task_queue.
        Tasks that wait too long are dropped.
        Returns (uploaded_this_slot, dropped_this_slot)
        """
        remaining_bw = config.MAX_BANDWIDTH_PER_SLOT
        unprocessed_comm = deque()
        uploaded_this_slot = []
        dropped_this_slot = []
        
        self.total_upload_time = 0.0
        
        while self.comm_queue:
            task = self.comm_queue.popleft()
            wait_time = (time_slot - task.generation_time) * config.TIME_SLOT_DURATION
            
            # Check for timeout before upload
            if wait_time > task.deadline:
                task.communication_delay = wait_time
                task.success = False
                task.compute_total_delay()
                dropped_this_slot.append(task)
                continue
                
            # MDDQN Hook: Only process tasks whose users are authorized
            if hasattr(self, '_mddqn_authorized_users') and self._mddqn_authorized_users is not None:
                if task.user_id not in self._mddqn_authorized_users:
                    unprocessed_comm.append(task)
                    continue
                    
            if task.task_size <= remaining_bw:
                # Task fully uploads this slot
                base_upload_time = task.task_size / (self.bandwidth * math.log2(1 + self.current_sinr)) if self.current_sinr > 0 else (task.task_size / 1e6) # fallback
                self.upload_queue.append(task)
                self.total_upload_time += base_upload_time
                task.communication_delay = wait_time + self.total_upload_time
                task.upload_completion_time = time_slot
                remaining_bw -= task.task_size
                
                # Move to compute queue
                self.task_queue.append(task)
                uploaded_this_slot.append(task)
            else:
                # Task waits entirely
                unprocessed_comm.append(task)
                
        self.comm_queue = unprocessed_comm
        self.current_load = len(self.task_queue)
        self.slot_upload_time = self.total_upload_time
        
        # Clear MDDQN mask for next slot
        if hasattr(self, '_mddqn_authorized_users'):
            self._mddqn_authorized_users = None
            
        return uploaded_this_slot, dropped_this_slot

    def process_tasks(self, time_slot: int) -> tuple:
        """
        Process tasks in the queue using FCFS ordering, up to slot capacity.
        Updates slot metrics and drains battery.
        Tasks that timeout in the queue are dropped.
        Returns (processed, dropped)
        """
        from simulator.computation import compute_processing_delay

        self._elapsed_slots = time_slot + 1  # 1-indexed count
        processed = []
        dropped = []
        cumulative_proc_time = 0.0
        
        # Reset slot metrics
        self.slot_cpu_time = 0.0
        self.slot_processed = 0
        self.slot_energy = 0.0
        
        # Battery-aware CPU throttling
        throttle_factor = 1.0
        battery_pct = self.remaining_battery / config.INITIAL_BATTERY
        if battery_pct < 0.10:
            throttle_factor = 0.60
        elif battery_pct < 0.20:
            throttle_factor = 0.80
            
        active_cpu_capacity = self.cpu_capacity * throttle_factor
        
        # Max cycles this UAV can process in one slot
        remaining_cycles = active_cpu_capacity * config.TIME_SLOT_DURATION
        
        unprocessed_queue = deque()

        # Continuous Execution for STD3 if fractions are provided
        if hasattr(self, '_std3_fractions') and self._std3_fractions is not None:
            active_tasks = list(self.task_queue)[:len(self._std3_fractions)]
            
            for i, task in enumerate(active_tasks):
                beta = self._std3_fractions[i]
                compute_wait_time = (time_slot - task.upload_completion_time) * config.TIME_SLOT_DURATION
                
                if task.communication_delay + compute_wait_time > task.deadline:
                    task.processing_delay = compute_wait_time
                    task.success = False
                    task.compute_total_delay()
                    dropped.append(task)
                    self.task_queue.remove(task)
                    continue
                    
                allocated_cycles = active_cpu_capacity * beta * config.TIME_SLOT_DURATION
                task.cpu_cycles -= allocated_cycles
                
                own_proc_time = allocated_cycles / active_cpu_capacity if active_cpu_capacity > 0 else 0
                cumulative_proc_time += own_proc_time
                remaining_cycles -= allocated_cycles
                
                if task.cpu_cycles <= 0:
                    task.processing_delay = compute_wait_time + cumulative_proc_time
                    task.compute_total_delay()
                    self.total_cpu_time += own_proc_time
                    self.slot_cpu_time += own_proc_time
                    self.total_processed += 1
                    self.slot_processed += 1
                    processed.append(task)
                    self.task_queue.remove(task)
            
            self._std3_fractions = None # Clear mask for next slot
            
        else:
            # Standard FCFS fallback
            while self.task_queue:
                task = self.task_queue.popleft()
                # Wait time since upload completed
                compute_wait_time = (time_slot - task.upload_completion_time) * config.TIME_SLOT_DURATION
                
                # Check timeout in compute queue
                if task.communication_delay + compute_wait_time > task.deadline:
                    task.processing_delay = compute_wait_time
                    task.success = False
                    task.compute_total_delay()
                    dropped.append(task)
                    continue
                    
                if task.cpu_cycles <= remaining_cycles:
                    # Process task
                    is_cached = getattr(task, 'is_cached', False) or (hasattr(self, 'cached_services') and task.service_type in self.cached_services)
                    own_proc_time = compute_processing_delay(task, self, active_cpu_capacity=active_cpu_capacity, is_cached=is_cached)
                    cumulative_proc_time += own_proc_time
                    remaining_cycles -= task.cpu_cycles
    
                    # The task's effective processing delay includes waiting
                    task.processing_delay = compute_wait_time + cumulative_proc_time
                    task.compute_total_delay()
    
                    self.total_cpu_time += own_proc_time
                    self.slot_cpu_time += own_proc_time
                    self.total_processed += 1
                    self.slot_processed += 1
                    processed.append(task)
                else:
                    # Capacity reached, keep remaining tasks in queue for next slot
                    unprocessed_queue.append(task)
    
            # Update Queues
            self.task_queue = unprocessed_queue

        self.upload_queue.clear()
        
        # Update current slot load
        self.current_load = len(self.task_queue)
        
        # Drain Battery
        hover_energy = config.POWER_HOVER * config.TIME_SLOT_DURATION
        flight_energy = 0.0 # Will be populated in Phase 7 when UAVs move
        comm_energy = self.slot_upload_time * config.POWER_TX
        comp_energy = (active_cpu_capacity * config.TIME_SLOT_DURATION - remaining_cycles) * config.ENERGY_PER_CYCLE
        self.slot_energy = hover_energy + flight_energy + comm_energy + comp_energy
        self.remaining_battery -= self.slot_energy

        return processed, dropped

    def get_cpu_utilization(self, total_time: float) -> float:
        """
        Compute CPU utilization as a fraction of total available CPU time.

        Args:
            total_time: total simulation time in seconds.

        Returns:
            CPU utilization ratio in [0, 1].
        """
        if total_time <= 0:
            return 0.0
        return min(self.total_cpu_time / total_time, 1.0)

    def reset(self) -> None:
        """Reset runtime state for a new simulation run."""
        self.upload_queue.clear()
        self.comm_queue.clear()
        self.task_queue.clear()
        self.current_load = 0
        self.total_processed = 0
        self.total_cpu_time = 0.0
        self.total_upload_time = 0.0
        self._elapsed_slots = 0
        self.slot_cpu_time = 0.0
        self.slot_upload_time = 0.0
        self.slot_processed = 0
        self.slot_energy = 0.0
        self.remaining_battery = config.INITIAL_BATTERY
        self.current_interference = 0.0
        self.current_sinr = 0.0

    def get_twin_state(self) -> dict:
        """Extract a lightweight primitive-only state dictionary for the Digital Twin."""
        return {
            "uav_id": self.uav_id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "z": round(self.z, 2),
            "cpu_capacity": self.cpu_capacity,
            "remaining_battery": round(self.remaining_battery, 2),
            "current_sinr": round(self.current_sinr, 2),
            "current_load": self.current_load,
            "upload_queue_len": len(self.upload_queue),
            "comm_queue_len": len(self.comm_queue),
            "task_queue_len": len(self.task_queue),
            "slot_cpu_time": round(self.slot_cpu_time, 4),
            "slot_upload_time": round(self.slot_upload_time, 4)
        }

    def apply_mddqn_mask(self, authorized_user_ids: set):
        """Phase 8 MDDQN: Provide set of user_ids authorized to use uplink this slot."""
        self._mddqn_authorized_users = authorized_user_ids
        
    def apply_std3_fractions(self, fractions: list):
        """Phase 9 STD3: Provide CPU fractions for active tasks."""
        self._std3_fractions = fractions

    def __repr__(self) -> str:
        return (
            f"UAV(id={self.uav_id}, pos=({self.x:.0f},{self.y:.0f},{self.z:.0f}), "
            f"processed={self.total_processed}, "
            f"cpu_time={self.total_cpu_time:.2f}s)"
        )
