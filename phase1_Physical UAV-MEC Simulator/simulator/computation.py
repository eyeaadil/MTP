"""
Computation Model
=================
Models the processing delay at a UAV-MEC server.

Formula:
    processing_time = task.cpu_cycles / uav.cpu_capacity
"""


import numpy as np

def compute_processing_delay(task, uav, active_cpu_capacity: float = None, is_cached: bool = True) -> float:
    """
    Compute the processing delay for a task on a UAV.

    Args:
        task: Task object (has cpu_cycles — required CPU cycles).
        uav:  UAV object (has cpu_capacity — cycles per second).
        active_cpu_capacity: Optional override for throttled CPU capacity.
        is_cached: Boolean indicating if the service is cached on the UAV.

    Returns:
        Processing time in seconds.
    """
    capacity = active_cpu_capacity if active_cpu_capacity is not None else uav.cpu_capacity
    if capacity <= 0:
        return float('inf')

    execution_time = task.cpu_cycles / capacity
    
    # Simulate container image pulling / cold start delay
    cold_start_penalty = 0.0 if is_cached else np.random.uniform(0.2, 0.8) 
    
    return execution_time + cold_start_penalty
