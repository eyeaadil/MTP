"""
User Model
==========
Represents a mobile user in the MEC coverage area.
"""

import math
import random
from dataclasses import dataclass, field
from typing import Optional, List

from config import TASK_ARRIVAL_RATE


@dataclass
class User:
    """A mobile user that generates MEC tasks."""

    user_id: int
    x: float  # x-coordinate in meters
    y: float  # y-coordinate in meters

    task_arrival_rate: float = TASK_ARRIVAL_RATE  # Base λ for Poisson distribution
    associated_uav: Optional[int] = None  # UAV ID of associated UAV
    service_request_history: List[dict] = field(default_factory=list)
    
    # ── Traffic State ──
    traffic_state: str = field(default_factory=lambda: random.choice(['Idle', 'Browsing', 'Streaming']))

    # ── Mobility State ──
    speed: float = 0.0 # current speed m/s
    max_speed: float = field(default_factory=lambda: random.choice([1.2, 3.0, 10.0])) # Walking, Running, Vehicle
    acceleration: float = field(default_factory=lambda: random.uniform(0.5, 2.0)) # m/s^2
    pause_time_remaining: int = 0 # slots remaining to pause
    target_x: Optional[float] = None
    target_y: Optional[float] = None

    def move(self, area_x: float, area_y: float, hotspots: List[dict] = None) -> None:
        """
        Move the user towards a target location.
        If no target exists, pick a new random target, heavily biased by hotspots.
        """
        if self.pause_time_remaining > 0:
            self.pause_time_remaining -= 1
            self.speed = max(0.0, self.speed - self.acceleration) # decelerate to stop
            return

        if self.target_x is None or self.target_y is None:
            self._pick_new_target(area_x, area_y, hotspots)

        dx = self.target_x - self.x
        dy = self.target_y - self.y
        dist = math.sqrt(dx**2 + dy**2)

        # Accelerate towards max speed
        self.speed = min(self.max_speed, self.speed + self.acceleration)

        if dist < self.speed:
            # Reached target
            self.x = self.target_x
            self.y = self.target_y
            self.target_x = None
            self.target_y = None
            self.pause_time_remaining = random.randint(5, 20) # pause for 5-20 slots
        else:
            # Move towards target
            self.x += (dx / dist) * self.speed
            self.y += (dy / dist) * self.speed

        # Ensure bounds
        self.x = max(0.0, min(self.x, area_x))
        self.y = max(0.0, min(self.y, area_y))

    def _pick_new_target(self, area_x: float, area_y: float, hotspots: List[dict]) -> None:
        """Pick a new destination, with a high chance to pick a point near a hotspot."""
        if hotspots and random.random() < 0.8:  # 80% chance to head to a hotspot
            # Weight choice by hotspot intensity
            total_intensity = sum(hs.get('intensity', 1.0) for hs in hotspots)
            r_val = random.uniform(0, total_intensity)
            current_sum = 0.0
            chosen_hs = hotspots[0]
            for hs in hotspots:
                current_sum += hs.get('intensity', 1.0)
                if r_val <= current_sum:
                    chosen_hs = hs
                    break
                    
            radius = chosen_hs.get('radius', 500)
            angle = random.uniform(0, 2 * math.pi)
            r = random.uniform(0, radius)
            self.target_x = chosen_hs['x'] + r * math.cos(angle)
            self.target_y = chosen_hs['y'] + r * math.sin(angle)
        else:
            self.target_x = random.uniform(0, area_x)
            self.target_y = random.uniform(0, area_y)
            
        self.target_x = max(0.0, min(self.target_x, area_x))
        self.target_y = max(0.0, min(self.target_y, area_y))

    def record_request(self, task_info: dict) -> None:
        """Record a service request in the user's history."""
        self.service_request_history.append(task_info)

    def _update_traffic_state(self) -> None:
        """Markov-Modulated Poisson Process (MMPP) state transition."""
        transitions = {
            'Idle': {'Idle': 0.95, 'Browsing': 0.04, 'Streaming': 0.01},
            'Browsing': {'Idle': 0.10, 'Browsing': 0.85, 'Streaming': 0.05},
            'Streaming': {'Idle': 0.05, 'Browsing': 0.15, 'Streaming': 0.80}
        }
        probs = transitions[self.traffic_state]
        self.traffic_state = random.choices(list(probs.keys()), weights=list(probs.values()), k=1)[0]
        
    @property
    def dynamic_task_arrival_rate(self) -> float:
        """Returns the current task arrival rate based on the MMPP state."""
        rates = {
            'Idle': self.task_arrival_rate * 0.1,
            'Browsing': self.task_arrival_rate * 1.0,
            'Streaming': self.task_arrival_rate * 5.0
        }
        return rates[self.traffic_state]

    def get_twin_state(self) -> dict:
        """Extract a lightweight primitive-only state dictionary for the Digital Twin."""
        return {
            "user_id": self.user_id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "traffic_state": self.traffic_state,
            "dynamic_arrival_rate": round(self.dynamic_task_arrival_rate, 4),
            "associated_uav": self.associated_uav
        }

    def __repr__(self) -> str:
        return (
            f"User(id={self.user_id}, pos=({self.x:.0f},{self.y:.0f}), "
            f"uav={self.associated_uav})"
        )
