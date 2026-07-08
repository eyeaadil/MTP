import math
from typing import List, Tuple, Dict
from .kmeans_clustering import KMeansClusterer
from .swarm import Swarm

class HKPSO:
    """
    Hybrid K-Means Particle Swarm Optimization (HKPSO).
    Integrates clustering (K-Means) with evolutionary optimization (PSO)
    to find the optimal physical deployment coordinates for UAVs.
    """
    
    def __init__(self, num_uavs: int, bounds: Tuple[float, float], uav_altitude: float = 100.0,
                 coverage_radius: float = 500.0, weight_distance: float = 0.0025):
        self.num_uavs = num_uavs
        self.bounds = bounds
        self.h = uav_altitude
        self.R = coverage_radius

        # PSO Hyperparameters
        self.num_particles = 30
        self.max_iterations = 50
        self.w_start = 0.9
        self.w_end = 0.4
        self.c1 = 2.0
        self.c2 = 2.0

        # Fitness Weights. The distance weight prices flight energy into the
        # plan: with 0.0025, 400 m of flight must buy one covered percent of
        # users. Pre-event proactive planning may pass a lower weight —
        # repositioning during the idle window is amortized over the whole
        # event, unlike mid-event churn.
        self.weight_coverage = 1.0
        self.weight_distance = weight_distance
        
    def _calculate_distance(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """
        Calculates 3D distance between user and UAV.
        d_ij = sqrt((x_i - x_j)^2 + (y_i - y_j)^2 + h^2)
        """
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + self.h**2)
        
    def _fitness_function(self, uav_positions: List[Tuple[float, float]], user_positions: List[Tuple[float, float]], current_uav_positions: List[Tuple[float, float]] = None) -> float:
        """
        Calculates the fitness of a given UAV deployment.
        Fitness = w1 * Coverage - w2 * Movement_Energy - w3 * Load_Imbalance
        """
        if not user_positions:
            return 0.0
            
        covered_users = 0
        uav_loads = [0] * len(uav_positions)
        
        for ux, uy in user_positions:
            min_dist = float('inf')
            nearest_uav = -1
            
            for idx, (uav_x, uav_y) in enumerate(uav_positions):
                dist = self._calculate_distance((ux, uy), (uav_x, uav_y))
                if dist < min_dist:
                    min_dist = dist
                    nearest_uav = idx
                    
            if min_dist <= self.R:
                covered_users += 1
                if nearest_uav != -1:
                    uav_loads[nearest_uav] += 1
                
        coverage_ratio = covered_users / len(user_positions)
        
        # Calculate Load Balance Penalty (Standard Deviation of loads)
        import statistics
        lbi = 0.0
        if len(uav_loads) > 1:
            lbi = statistics.stdev(uav_loads)
            
        # Weight LBI penalty so it forces UAVs to spread out but doesn't override coverage
        weight_lbi = 0.2
        lbi_penalty = lbi * weight_lbi
        
        # Energy/Distance penalty (to avoid unnecessary long flights)
        movement_penalty = 0.0
        if current_uav_positions:
            total_dist = 0.0
            # Assuming UAVs are ordered 0..N
            for i in range(len(uav_positions)):
                dist = math.hypot(uav_positions[i][0] - current_uav_positions[i][0], 
                                  uav_positions[i][1] - current_uav_positions[i][1])
                total_dist += dist
            movement_penalty = total_dist * self.weight_distance
            
        # Collision/Repulsion penalty (forces formation spacing)
        collision_penalty = 0.0
        for i in range(len(uav_positions)):
            for j in range(i + 1, len(uav_positions)):
                d = self._calculate_distance(uav_positions[i], uav_positions[j])
                if d < 300.0:
                    collision_penalty += (300.0 - d) * 0.1
                    
        return (self.weight_coverage * coverage_ratio * 100.0) - movement_penalty - lbi_penalty - collision_penalty
        
    def optimize(self, user_positions: List[Tuple[float, float]], current_uav_positions: List[Tuple[float, float]] = None) -> List[Tuple[float, float]]:
        """
        Runs the full HKPSO algorithm.
        Step 1: K-Means
        Step 2: Initialize Swarm (Hybrid)
        Step 3: PSO Loop
        """
        if not user_positions:
            # If no users, don't move
            return current_uav_positions if current_uav_positions else []
            
        # 1. Hybrid K-Means Initialization
        kmeans_centroids = KMeansClusterer.find_clusters(user_positions, self.num_uavs)
        
        # 2. Initialize Swarm
        swarm = Swarm(self.num_particles, self.num_uavs, self.bounds, initial_kmeans=kmeans_centroids)
        
        # Define fitness closure
        def fitness_func(positions):
            return self._fitness_function(positions, user_positions, current_uav_positions)
            
        # 3. PSO Loop
        for iteration in range(self.max_iterations):
            # Linearly decreasing inertia weight for better convergence
            w = self.w_start - (self.w_start - self.w_end) * (iteration / self.max_iterations)
            
            swarm.evaluate(fitness_func)
            swarm.optimize_step(w, self.c1, self.c2)
            
        return swarm.get_best_deployment()
