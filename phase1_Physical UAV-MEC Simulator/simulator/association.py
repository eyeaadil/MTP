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


def associate_users_to_uavs(users: List, uavs: List) -> None:
    """
    Assign each user to the nearest UAV based on 3D distance.

    The user's ``associated_uav`` field is set to the ``uav_id``
    of the closest UAV.

    Args:
        users: list of User objects (must have x, y attributes).
        uavs:  list of UAV objects (must have x, y, z, uav_id attributes).
    """
    for user in users:
        min_dist = float('inf')
        best_uav = 0

        for uav in uavs:
            dist = compute_distance_3d(user, uav)
            if dist < min_dist:
                min_dist = dist
                best_uav = uav.uav_id

        user.associated_uav = best_uav
