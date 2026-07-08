"""
Twin User
=========
Virtual mirror of a physical User in the UAV-MEC network.

Stores the same state as the real User object so the Digital Twin
always has an accurate picture of every user's position, association,
request rate, and current task count.

Example:
    Real User 5:  Location = (2500, 3000), Task Rate = 3
    Twin User 5:  Location = (2500, 3000), Task Rate = 3
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TwinUser:
    """Virtual representation of a mobile user."""

    user_id: int
    x: float                                # x-coordinate (meters)
    y: float                                # y-coordinate (meters)
    associated_uav: Optional[int] = None    # UAV ID the user is connected to
    request_rate: float = 0.0               # λ — task arrival rate
    active_tasks: int = 0                   # tasks generated in current slot
    speed: float = 0.0                      # mobility speed

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "user_id": self.user_id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "associated_uav": self.associated_uav,
            "request_rate": self.request_rate,
            "active_tasks": self.active_tasks,
            "speed": round(self.speed, 2),
        }

    @classmethod
    def from_real_user(cls, user, active_tasks: int = 0) -> "TwinUser":
        """
        Create a TwinUser from a real User object.

        Args:
            user: models.user.User instance.
            active_tasks: number of tasks this user generated in the current slot.

        Returns:
            TwinUser mirroring the real user's state.
        """
        return cls(
            user_id=user.user_id,
            x=user.x,
            y=user.y,
            associated_uav=user.associated_uav,
            request_rate=user.task_arrival_rate,
            active_tasks=active_tasks,
            speed=getattr(user, 'speed', 0.0)
        )

    def update_from_real_user(self, user, active_tasks: int = 0) -> None:
        """Update TwinUser attributes in-place from a real User to save reallocation overhead."""
        self.x = user.x
        self.y = user.y
        self.associated_uav = user.associated_uav
        self.request_rate = user.task_arrival_rate
        self.active_tasks = active_tasks
        self.speed = getattr(user, 'speed', 0.0)

    def __repr__(self) -> str:
        return (
            f"TwinUser(id={self.user_id}, pos=({self.x:.0f},{self.y:.0f}), "
            f"uav={self.associated_uav}, tasks={self.active_tasks})"
        )
