"""
Twin UAV
========
Virtual mirror of a physical UAV-MEC server.

Stores the same state as the real UAV object: position, CPU usage,
bandwidth usage, queue length, load, and energy consumption.

Example:
    Real  UAV 1:  CPU = 65%, Queue = 12
    Twin  UAV 1:  CPU = 65%, Queue = 12
"""

from dataclasses import dataclass


# Energy model: approximate energy per CPU-second (Joules)
# Based on typical UAV-MEC server power consumption (~50W for compute)
ENERGY_PER_CPU_SECOND = 50.0  # Watts → Joules per second


@dataclass
class TwinUAV:
    """Virtual representation of a UAV-MEC server."""

    uav_id: int
    x: float                    # x-coordinate (meters)
    y: float                    # y-coordinate (meters)
    z: float                    # altitude (meters)

    cpu_usage: float = 0.0      # CPU utilization ratio [0, 1]
    bandwidth_usage: float = 0.0  # bandwidth utilization ratio [0, 1]
    queue_length: int = 0       # tasks currently in queue
    load: int = 0               # current load (tasks in slot)
    energy_usage: float = 0.0   # cumulative energy consumed (Joules)
    total_processed: int = 0    # total tasks processed so far
    
    # ── Slot Metrics & Battery ──
    slot_cpu_usage: float = 0.0
    slot_bandwidth_usage: float = 0.0
    slot_queue_length: int = 0
    comm_queue_length: int = 0
    slot_energy_usage: float = 0.0
    remaining_battery: float = 100000.0
    
    # ── Energy Breakdown ──
    hover_energy: float = 0.0
    flight_energy: float = 0.0
    comm_energy: float = 0.0
    compute_energy: float = 0.0
    
    # ── Mobility History ──
    prev_x: float = 0.0
    prev_y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "uav_id": self.uav_id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "z": round(self.z, 2),
            "cpu_usage": round(self.cpu_usage, 6),
            "bandwidth_usage": round(self.bandwidth_usage, 6),
            "queue_length": self.queue_length,
            "load": self.load,
            "energy_usage": round(self.energy_usage, 4),
            "total_processed": self.total_processed,
            "slot_cpu_usage": round(self.slot_cpu_usage, 6),
            "slot_bandwidth_usage": round(self.slot_bandwidth_usage, 6),
            "slot_queue_length": self.slot_queue_length,
            "comm_queue_length": self.comm_queue_length,
            "slot_energy_usage": round(self.slot_energy_usage, 4),
            "remaining_battery": round(self.remaining_battery, 4),
            "hover_energy": round(self.hover_energy, 4),
            "flight_energy": round(self.flight_energy, 4),
            "comm_energy": round(self.comm_energy, 4),
            "compute_energy": round(self.compute_energy, 4),
            "prev_x": round(self.prev_x, 2),
            "prev_y": round(self.prev_y, 2),
            "vx": round(self.vx, 2),
            "vy": round(self.vy, 2),
        }

    @classmethod
    def from_real_uav(cls, uav, elapsed_time: float, num_users: int = 100) -> "TwinUAV":
        """
        Create a TwinUAV from a real UAV object, incorporating realistic synchronization error.

        Args:
            uav: models.uav.UAV instance.
            elapsed_time: total elapsed simulation time so far (seconds).
            num_users: total number of users to scale the sync error.

        Returns:
            TwinUAV mirroring the real UAV's state with slight transmission error.
        """
        import random
        # Base max error scaled by number of users (0.2% for 100 up to ~1% for 500)
        max_noise = (num_users / 100.0) * 0.002
        noise = random.uniform(-max_noise, max_noise)

        # CPU utilization = total CPU time used / total elapsed time
        cpu_util = 0.0
        if elapsed_time > 0:
            cpu_util = min(uav.total_cpu_time / elapsed_time, 1.0)
            cpu_util = max(0.0, min(cpu_util + noise, 1.0))

        # Bandwidth utilization = total upload time / total elapsed time
        bw_util = 0.0
        if elapsed_time > 0:
            bw_util = min(uav.total_upload_time / elapsed_time, 1.0)

        # Energy: approximate from CPU time
        energy = uav.total_cpu_time * ENERGY_PER_CPU_SECOND

        # Slot metrics
        time_slot_duration = 1.0 # default from config
        slot_cpu_util = min(getattr(uav, 'slot_cpu_time', 0.0) / time_slot_duration, 1.0)
        slot_cpu_util = max(0.0, min(slot_cpu_util + noise, 1.0))
        slot_bw_util = min(getattr(uav, 'slot_upload_time', 0.0) / time_slot_duration, 1.0)

        return cls(
            uav_id=uav.uav_id,
            x=uav.x,
            y=uav.y,
            z=uav.z,
            cpu_usage=cpu_util,
            bandwidth_usage=bw_util,
            queue_length=len(uav.task_queue),
            load=uav.current_load,
            energy_usage=energy,
            total_processed=uav.total_processed,
            slot_cpu_usage=slot_cpu_util,
            slot_bandwidth_usage=slot_bw_util,
            slot_queue_length=len(uav.task_queue),
            comm_queue_length=len(uav.comm_queue),
            slot_energy_usage=getattr(uav, 'slot_energy', 0.0),
            remaining_battery=getattr(uav, 'remaining_battery', 100000.0),
            hover_energy=getattr(uav, 'hover_energy', 0.0),
            flight_energy=getattr(uav, 'flight_energy', 0.0),
            comm_energy=getattr(uav, 'comm_energy', 0.0),
            compute_energy=getattr(uav, 'compute_energy', 0.0),
            prev_x=getattr(uav, 'prev_x', uav.x),
            prev_y=getattr(uav, 'prev_y', uav.y),
            vx=getattr(uav, 'vx', 0.0),
            vy=getattr(uav, 'vy', 0.0),
        )

    def update_from_real_uav(self, uav, elapsed_time: float, num_users: int = 100) -> None:
        """Update TwinUAV attributes in-place from a real UAV to save reallocation overhead."""
        import random
        max_noise = (num_users / 100.0) * 0.002
        noise = random.uniform(-max_noise, max_noise)

        cpu_util = 0.0
        if elapsed_time > 0:
            cpu_util = min(uav.total_cpu_time / elapsed_time, 1.0)
            cpu_util = max(0.0, min(cpu_util + noise, 1.0))

        bw_util = 0.0
        if elapsed_time > 0:
            bw_util = min(uav.total_upload_time / elapsed_time, 1.0)

        time_slot_duration = 1.0
        slot_cpu_util = min(getattr(uav, 'slot_cpu_time', 0.0) / time_slot_duration, 1.0)
        slot_cpu_util = max(0.0, min(slot_cpu_util + noise, 1.0))
        slot_bw_util = min(getattr(uav, 'slot_upload_time', 0.0) / time_slot_duration, 1.0)

        self.x = uav.x
        self.y = uav.y
        self.z = uav.z
        self.cpu_usage = cpu_util
        self.bandwidth_usage = bw_util
        self.queue_length = len(uav.task_queue)
        self.load = uav.current_load
        self.energy_usage = uav.total_cpu_time * ENERGY_PER_CPU_SECOND
        self.total_processed = uav.total_processed
        self.slot_cpu_usage = slot_cpu_util
        self.slot_bandwidth_usage = slot_bw_util
        self.slot_queue_length = len(uav.task_queue)
        self.comm_queue_length = len(uav.comm_queue)
        self.slot_energy_usage = getattr(uav, 'slot_energy', 0.0)
        self.remaining_battery = getattr(uav, 'remaining_battery', 100000.0)
        self.hover_energy = getattr(uav, 'hover_energy', 0.0)
        self.flight_energy = getattr(uav, 'flight_energy', 0.0)
        self.comm_energy = getattr(uav, 'comm_energy', 0.0)
        self.compute_energy = getattr(uav, 'compute_energy', 0.0)
        self.prev_x = getattr(uav, 'prev_x', uav.x)
        self.prev_y = getattr(uav, 'prev_y', uav.y)
        self.vx = getattr(uav, 'vx', 0.0)
        self.vy = getattr(uav, 'vy', 0.0)

    def __repr__(self) -> str:
        return (
            f"TwinUAV(id={self.uav_id}, "
            f"cpu={self.cpu_usage*100:.1f}%, "
            f"bw={self.bandwidth_usage*100:.1f}%, "
            f"queue={self.queue_length}, "
            f"processed={self.total_processed})"
        )
