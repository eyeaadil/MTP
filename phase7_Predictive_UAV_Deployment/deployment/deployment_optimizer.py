import random
from typing import List, Tuple, Dict
from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario
from .hkpso import HKPSO

class DeploymentOptimizer:
    """
    Acts as the bridge between Digital Twin Scenarios and the HKPSO algorithm.
    Extracts the future expected user distributions and robustly plans the UAV deployments.
    """
    def __init__(self, num_uavs: int, bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
                 weight_distance: float = 0.0025):
        self.hkpso = HKPSO(num_uavs, bounds, weight_distance=weight_distance)
        
    def extract_expected_user_positions(self, scenarios: List[Scenario], total_future_users: int = 500) -> List[Tuple[float, float]]:
        """
        Samples future user positions by weighting the scenarios mathematically.
        This provides a robust particle field for HKPSO to optimize over.
        """
        if not scenarios:
            return []
            
        future_positions = []
        
        # Normalize squared probabilities
        sum_sq = sum(s.probability ** 2 for s in scenarios)
        
        for scen in scenarios:
            # FIX: Square the probability to heavily favor the dominant scenarios 
            # and avoid getting stuck between two disjoint hotspots.
            adjusted_prob = (scen.probability ** 2) / sum_sq
            scen_users = int(total_future_users * adjusted_prob)
            
            hx, hy = scen.hotspot_location
            
            for _ in range(scen_users):
                # FIX: Tighten the Gaussian spread from 250 to 100 to create clear targets for K-Means
                x = max(self.hkpso.bounds[0][0], min(self.hkpso.bounds[0][1], random.gauss(hx, 100)))
                y = max(self.hkpso.bounds[1][0], min(self.hkpso.bounds[1][1], random.gauss(hy, 100)))
                future_positions.append((x, y))
                
        return future_positions
        
    def generate_deployment_plan(self, scenarios: List[Scenario], current_uav_positions: Dict[int, Tuple[float, float, float]], uav_objects: List = None) -> Dict[int, Tuple[float, float, float]]:
        """
        Runs the Predictive HKPSO using future scenarios.
        Returns: {uav_id: (new_x, new_y, new_z)}
        """
        if not scenarios or not current_uav_positions:
            return current_uav_positions
            
        uav_ids = list(current_uav_positions.keys())
        current_coords = [current_uav_positions[uid] for uid in uav_ids]
        
        # Predict future user positions
        future_users = self.extract_expected_user_positions(scenarios)
        
        uav_loads = [0.0] * len(uav_ids)
        if uav_objects:
            uav_dict = {u.uav_id: u for u in uav_objects}
            for i, uid in enumerate(uav_ids):
                if uid in uav_dict:
                    u = uav_dict[uid]
                    # Proxy for load: task queue + heavy weight for active cached services
                    base_load = float(len(getattr(u, 'task_queue', [])))
                    if hasattr(u, 'cached_services'):
                        # Phase 1/5 might use dictionary or list for caches
                        if isinstance(u.cached_services, dict):
                            base_load += len(u.cached_services) * 5.0
                    uav_loads[i] = base_load
        
        # Optimize using HKPSO
        best_coords = self.hkpso.optimize(future_users, current_coords, uav_loads=uav_loads)
        
        # Map back to UAV IDs
        plan = {}
        for i, uid in enumerate(uav_ids):
            if i < len(best_coords):
                plan[uid] = best_coords[i]
            else:
                plan[uid] = current_coords[i]
                
        return plan
