"""
Communication Model
====================
Shannon-based wireless communication between users and UAVs.

Formulas:
    1. Distance (3D):   d = sqrt((ux - uav_x)^2 + (uy - uav_y)^2 + uav_z^2)
    2. Channel gain:    g = g_ref / d^alpha
    3. SNR:             SNR = (P_tx * g) / N_0
    4. Transmission rate (Shannon):  R = B * log2(1 + SNR)
    5. Upload time:     t_upload = task_size_bits / R

The raw upload time is computed here.  Bandwidth contention (upload queuing)
is handled by UAV.enqueue_upload() which accumulates delays.
"""

import numpy as np

from config import (
    TRANSMIT_POWER,
    CHANNEL_GAIN_REF,
    PATH_LOSS_EXPONENT,
    NOISE_POWER,
)


def compute_distance_3d(user, uav) -> float:
    """Compute 3D Euclidean distance between a user (ground) and a UAV."""
    dx = user.x - uav.x
    dy = user.y - uav.y
    dz = uav.z  # user is on the ground (z = 0)
    return np.sqrt(dx**2 + dy**2 + dz**2)


def compute_channel_gain(distance: float) -> float:
    """
    Compute channel gain using free-space path loss model
    with added log-normal shadowing and Rayleigh fading for dynamic variance.

    g = (g_ref / d^alpha) * shadowing * fading
    """
    if distance <= 0:
        distance = 1.0  # avoid division by zero
    
    path_loss = CHANNEL_GAIN_REF / (distance ** PATH_LOSS_EXPONENT)
    shadowing = np.random.lognormal(mean=0.0, sigma=0.3)
    fading = np.random.rayleigh(scale=1.0)
    
    return path_loss * shadowing * fading


def compute_transmission_rate(channel_gain: float, bandwidth: float, interference: float = 0.0) -> float:
    """
    Compute transmission rate using Shannon capacity formula.

    R = B * log2(1 + SNR)
    where SNR = (P_tx * g) / (N_0 + I)
    """
    snr = (TRANSMIT_POWER * channel_gain) / (NOISE_POWER + interference)
    rate = bandwidth * np.log2(1 + snr)
    return rate  # bits per second


def compute_raw_upload_time(user, uav, task, interference: float = 0.0) -> float:
    """
    Compute the raw (un-queued) upload time for a single task.

    This is the time this task alone would take to upload, without
    considering bandwidth contention from other tasks.

    Args:
        user: User object (has x, y coordinates).
        uav:  UAV object (has x, y, z coordinates and bandwidth).
        task: Task object (has task_size in bits).
        interference: Interference from other transmitting users.

    Returns:
        Raw upload time in seconds.
    """
    distance = compute_distance_3d(user, uav)
    gain = compute_channel_gain(distance)
    rate = compute_transmission_rate(gain, uav.bandwidth, interference=interference)

    if rate <= 0:
        return float('inf')

    return task.task_size / rate


def compute_communication_delay(user, uav, task, interference: float = 0.0) -> float:
    """
    Compute the full communication delay for a task, including
    upload queue contention at the UAV.

    The UAV has a single uplink channel shared by all users
    associated with it. Tasks are uploaded in FCFS order within
    each time slot — each task must wait for all prior uploads
    to complete before its own upload begins.

    Args:
        user: User object.
        uav:  UAV object.
        task: Task object.
        interference: Interference from other transmitting users.

    Returns:
        Effective upload time in seconds (including queue wait).
    """
    raw_time = compute_raw_upload_time(user, uav, task, interference=interference)
    # Enqueue in the UAV's upload queue — returns cumulative delay
    effective_delay = uav.enqueue_upload(task, raw_time)
    return effective_delay
