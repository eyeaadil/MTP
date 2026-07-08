"""
Computation Model
=================
Models the processing delay at a UAV-MEC server.

Formula:
    processing_time = task.cpu_cycles / uav.cpu_capacity
"""


def compute_processing_delay(task, uav) -> float:
    """
    Compute the processing delay for a task on a UAV.

    Args:
        task: Task object (has cpu_cycles — required CPU cycles).
        uav:  UAV object (has cpu_capacity — cycles per second).

    Returns:
        Processing time in seconds.
    """
    if uav.cpu_capacity <= 0:
        return float('inf')

    return task.cpu_cycles / uav.cpu_capacity
