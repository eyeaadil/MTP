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
    
    def __init__(self, num_uavs: int, bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]], uav_altitude: float = 100.0,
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
        
    def _fitness_function(self, uav_positions: List[Tuple[float, float, float]], user_positions: List[Tuple[float, float]], current_uav_positions: List[Tuple[float, float, float]] = None, uav_loads: List[float] = None) -> float:
        """
        Calculates the fitness of a given UAV deployment.
        Fitness = w1 * Coverage - w2 * Movement_Energy - w3 * Load_Imbalance
        """
        if not user_positions:
            return 0.0
            
        covered_users = 0
        uav_loads = [0] * len(uav_positions)
        
        uav_capacity = max(50, int(len(user_positions) * 0.35)) # Max 35% of total users per UAV
        
        for ux, uy in user_positions:
            # Find all UAVs in range, sorted by distance
            distances = []
            for idx, (uav_x, uav_y, uav_z) in enumerate(uav_positions):
                dist = math.sqrt((ux - uav_x)**2 + (uy - uav_y)**2 + (0 - uav_z)**2)
                distances.append((dist, idx))
            
            distances.sort(key=lambda x: x[0])
            
            for dist, idx in distances:
                if dist <= self.R:
                    if uav_loads[idx] < uav_capacity:
                        uav_loads[idx] += 1
                        covered_users += 1
                        break # User successfully covered by this UAV
                
        coverage_ratio = covered_users / len(user_positions)
        
        # Calculate Load Balance Penalty (Standard Deviation of loads)
        import statistics
        lbi = 0.0
        if len(uav_loads) > 1:
            lbi = statistics.stdev(uav_loads)
            
        # Weight LBI penalty so it forces UAVs to spread out but doesn't override coverage
        # Set to 0.0 because the capacity limit already perfectly balances the load!
        weight_lbi = 0.0
        lbi_penalty = lbi * weight_lbi
        
        # Energy/Distance penalty (to avoid unnecessary long flights)
        movement_penalty = 0.0
        if current_uav_positions:
            for i in range(len(uav_positions)):
                dist = math.sqrt((uav_positions[i][0] - current_uav_positions[i][0])**2 + 
                                 (uav_positions[i][1] - current_uav_positions[i][1])**2 + 
                                 (uav_positions[i][2] - current_uav_positions[i][2])**2)
                # Quadratic flight energy penalty forces local adjustments over cross-map flights
                movement_penalty += ((dist ** 2) * self.weight_distance)
            
        # Collision/Repulsion penalty (forces formation spacing)
        collision_penalty = 0.0
        MIN_RADIO_SEPARATION = self.R # Strict penalty for overlapping coverage areas
        for i in range(len(uav_positions)):
            for j in range(i + 1, len(uav_positions)):
                d = math.sqrt((uav_positions[i][0] - uav_positions[j][0])**2 + 
                              (uav_positions[i][1] - uav_positions[j][1])**2 + 
                              (uav_positions[i][2] - uav_positions[j][2])**2)
                if d < MIN_RADIO_SEPARATION:
                    # Heavy exponentially increasing penalty the closer they get
                    collision_penalty += ((MIN_RADIO_SEPARATION - d) ** 2) * 5.0
                    
        return (self.weight_coverage * coverage_ratio * 100.0) - movement_penalty - lbi_penalty - collision_penalty
        
    def optimize(self, user_positions: List[Tuple[float, float]], current_uav_positions: List[Tuple[float, float, float]] = None, uav_loads: List[float] = None) -> List[Tuple[float, float, float]]:
        """
        Runs the full HKPSO algorithm.
        Step 1: K-Means
        Step 2: Initialize Swarm (Hybrid)
        Step 3: PSO Loop
        """
        if not user_positions:
            # If no users, don't move
            return current_uav_positions if current_uav_positions else []
            
        # 1. Demand-Aware K-Means Initialization
        uav_capacity = max(50, int(len(user_positions) * 0.35))
        k = min(self.num_uavs, math.ceil(len(user_positions) / uav_capacity))
        raw_centroids = KMeansClusterer.find_clusters(user_positions, k, self.bounds[0][1], self.bounds[1][1])
        
        # 2. Bipartite Matching
        frozen_uavs = []
        if current_uav_positions and raw_centroids:
            from scipy.optimize import linear_sum_assignment
            import numpy as np
            cost = np.zeros((len(raw_centroids), len(current_uav_positions)))
            for i, c in enumerate(raw_centroids):
                for j, u in enumerate(current_uav_positions):
                    cost[i][j] = math.sqrt((c[0]-u[0])**2 + (c[1]-u[1])**2)
                    
            row_ind, col_ind = linear_sum_assignment(cost)
            assigned_uav_indices = set(col_ind)
            frozen_uavs = [i for i in range(self.num_uavs) if i not in assigned_uav_indices]
            
            kmeans_centroids = []
            for i in range(self.num_uavs):
                if i in assigned_uav_indices:
                    centroid_idx = row_ind[list(col_ind).index(i)]
                    kmeans_centroids.append(raw_centroids[centroid_idx])
                else:
                    kmeans_centroids.append((current_uav_positions[i][0], current_uav_positions[i][1]))
        else:
            kmeans_centroids = raw_centroids
            while len(kmeans_centroids) < self.num_uavs:
                kmeans_centroids.append((self.bounds[0][1]/2, self.bounds[1][1]/2))
        
        # 2. Initialize Swarm
        swarm = Swarm(self.num_particles, self.num_uavs, self.bounds, initial_kmeans=kmeans_centroids)
        
        # Define fitness closure
        def fitness_func(positions):
            return self._fitness_function(positions, user_positions, current_uav_positions, uav_loads)
            
        # 3. PSO Loop
        for iteration in range(self.max_iterations):
            # Linearly decreasing inertia weight for better convergence
            w = self.w_start - (self.w_start - self.w_end) * (iteration / self.max_iterations)
            
            swarm.evaluate(fitness_func)
            swarm.optimize_step(w, self.c1, self.c2)
            
            # Enforce frozen UAVs
            if frozen_uavs and current_uav_positions:
                for i in range(self.num_particles):
                    for idx in frozen_uavs:
                        if idx < self.num_uavs:
                            swarm.particles[i].position[idx * 3] = current_uav_positions[idx][0]
                            swarm.particles[i].position[idx * 3 + 1] = current_uav_positions[idx][1]
                            swarm.particles[i].position[idx * 3 + 2] = current_uav_positions[idx][2]
                            
        # Ensure final global best also respects frozen UAVs
        best_pos = swarm.get_best_deployment()
        if frozen_uavs and current_uav_positions:
            best_list = list(best_pos)
            for idx in frozen_uavs:
                if idx < self.num_uavs:
                    best_list[idx] = current_uav_positions[idx]
            return best_list
            
        return best_pos
