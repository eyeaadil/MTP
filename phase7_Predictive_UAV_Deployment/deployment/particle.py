import numpy as np
from typing import List, Tuple

class Particle:
    """
    Represents a single deployment solution (positions for all N UAVs).
    """
    def __init__(self, num_uavs: int, bounds: Tuple[float, float], initial_positions: List[Tuple[float, float]] = None):
        """
        Args:
            num_uavs: Number of UAVs to deploy
            bounds: Tuple of (min_val, max_val) for coordinate space
        """
        self.num_uavs = num_uavs
        self.bounds = bounds
        
        # Position is a flattened array: [x1, y1, x2, y2, ..., xN, yN]
        if initial_positions and len(initial_positions) == num_uavs:
            self.position = np.array(initial_positions).flatten()
        else:
            self.position = np.random.uniform(bounds[0], bounds[1], num_uavs * 2)
            
        # Velocity initialization
        v_max = (bounds[1] - bounds[0]) * 0.1
        self.velocity = np.random.uniform(-v_max, v_max, num_uavs * 2)
        
        # Best personal state
        self.pbest_position = np.copy(self.position)
        self.pbest_fitness = -float('inf')
        
        # Current fitness
        self.fitness = -float('inf')
        
    def get_uav_positions(self) -> List[Tuple[float, float]]:
        """Returns the flat array as a list of (x, y) tuples."""
        pos = []
        for i in range(self.num_uavs):
            pos.append((float(self.position[i*2]), float(self.position[i*2 + 1])))
        return pos
        
    def update_velocity(self, gbest_position: np.ndarray, w: float, c1: float, c2: float):
        """
        PSO Velocity Update Formula:
        v(t+1) = w*v(t) + c1*r1*(pbest - x) + c2*r2*(gbest - x)
        """
        r1 = np.random.rand(self.num_uavs * 2)
        r2 = np.random.rand(self.num_uavs * 2)
        
        cognitive = c1 * r1 * (self.pbest_position - self.position)
        social = c2 * r2 * (gbest_position - self.position)
        
        self.velocity = w * self.velocity + cognitive + social
        
        # Clamp velocity
        v_max = (self.bounds[1] - self.bounds[0]) * 0.2
        self.velocity = np.clip(self.velocity, -v_max, v_max)
        
    def update_position(self):
        """
        PSO Position Update Formula:
        x(t+1) = x(t) + v(t+1)
        """
        self.position = self.position + self.velocity
        self.position = np.clip(self.position, self.bounds[0], self.bounds[1])
