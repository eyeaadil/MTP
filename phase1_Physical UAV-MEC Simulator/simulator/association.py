"""
User-UAV Association
====================
Associates each user with the nearest UAV based on 3D Euclidean distance.

Algorithm:
    For each user, compute distance to every UAV and assign
    the user to the nearest one.
"""

from typing import List
from simulator.communication import compute_distance_3d


import numpy as np

def associate_users_to_uavs(users: List, uavs: List) -> None:
    """
    Assign each user to the nearest UAV based on 3D distance using NumPy broadcasting.

    The user's ``associated_uav`` field is set to the ``uav_id``
    of the closest UAV.

    Args:
        users: list of User objects (must have x, y attributes).
        uavs:  list of UAV objects (must have x, y, z, uav_id attributes).
    """
    if not users or not uavs:
        return
        
    # Extract coordinates into arrays
    user_coords = np.array([[u.x, u.y, 0] for u in users])
    uav_coords = np.array([[u.x, u.y, u.z] for u in uavs])
    
    # Calculate distance matrix using broadcasting
    # user_coords shape: (N, 1, 3), uav_coords shape: (M, 3)
    diff = user_coords[:, np.newaxis, :] - uav_coords
    distances = np.linalg.norm(diff, axis=2)
    
    # Find nearest UAV indices
    nearest_uav_indices = np.argmin(distances, axis=1)
    
    for i, user in enumerate(users):
        user.associated_uav = uavs[nearest_uav_indices[i]].uav_id
