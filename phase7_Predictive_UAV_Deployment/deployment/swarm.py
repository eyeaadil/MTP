from typing import List, Tuple, Callable
import numpy as np
from .particle import Particle

class Swarm:
    """
    Orchestrates the population of Particles for the PSO algorithm.
    """
    def __init__(self, num_particles: int, num_uavs: int, bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]], initial_kmeans: List[Tuple[float, float]] = None):
        self.num_particles = num_particles
        self.particles = []
        
        # Initialize first particle with K-Means centroids (Hybrid aspect)
        if initial_kmeans:
            initial_3d = []
            for x, y in initial_kmeans:
                z = np.random.uniform(bounds[2][0], bounds[2][1])
                initial_3d.append((x, y, z))
            self.particles.append(Particle(num_uavs, bounds, initial_3d))
        
        # Initialize remaining particles
        while len(self.particles) < num_particles:
            # We can slightly perturb the K-Means solution or just use random
            if initial_kmeans and np.random.rand() > 0.5:
                # 50% chance to be a mutated version of kmeans
                mutated = []
                for x, y in initial_kmeans:
                    mx = np.clip(x + np.random.normal(0, 500), bounds[0][0], bounds[0][1])
                    my = np.clip(y + np.random.normal(0, 500), bounds[1][0], bounds[1][1])
                    mz = np.random.uniform(bounds[2][0], bounds[2][1])
                    mutated.append((mx, my, mz))
                self.particles.append(Particle(num_uavs, bounds, mutated))
            else:
                self.particles.append(Particle(num_uavs, bounds))
            
        self.gbest_position = np.copy(self.particles[0].position)
        self.gbest_fitness = -float('inf')
        
    def evaluate(self, fitness_func: Callable[[List[Tuple[float, float]]], float]):
        """Evaluates all particles using the provided fitness function."""
        for particle in self.particles:
            uav_positions = particle.get_uav_positions()
            fitness = fitness_func(uav_positions)
            
            particle.fitness = fitness
            
            # Update personal best
            if fitness > particle.pbest_fitness:
                particle.pbest_fitness = fitness
                particle.pbest_position = np.copy(particle.position)
                
            # Update global best
            if fitness > self.gbest_fitness:
                self.gbest_fitness = fitness
                self.gbest_position = np.copy(particle.position)
                
    def optimize_step(self, w: float, c1: float, c2: float):
        """Advances the swarm by one iteration."""
        for particle in self.particles:
            particle.update_velocity(self.gbest_position, w, c1, c2)
            particle.update_position()
            
    def get_best_deployment(self) -> List[Tuple[float, float, float]]:
        """Returns the best (x,y,z) positions found for the UAVs."""
        pos = []
        num_uavs = len(self.gbest_position) // 3
        for i in range(num_uavs):
            pos.append((float(self.gbest_position[i*3]), float(self.gbest_position[i*3 + 1]), float(self.gbest_position[i*3 + 2])))
        return pos
