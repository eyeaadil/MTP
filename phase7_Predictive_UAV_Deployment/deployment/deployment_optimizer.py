import random
from typing import List, Tuple, Dict
from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario
from .hkpso import HKPSO

class DeploymentOptimizer:
    """
    Acts as the bridge between Digital Twin Scenarios and the HKPSO algorithm.
    Extracts the future expected user distributions and robustly plans the UAV deployments.
    """
    def __init__(self, num_uavs: int, bounds: Tuple[float, float],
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
        best_scen = max(scenarios, key=lambda s: s.probability)
        hx, hy = best_scen.hotspot_location
        
        # We only generate users around the highest-probability hotspot 
        # so the entire swarm commits to it instead of hedging across multiple potential hotspots.
        for _ in range(total_future_users):
            x = max(0, min(self.hkpso.bounds[1], random.gauss(hx, 250)))
            y = max(0, min(self.hkpso.bounds[1], random.gauss(hy, 250)))
            future_positions.append((x, y))
                
        return future_positions
        
    def generate_deployment_plan(self, scenarios: List[Scenario], current_uav_positions: Dict[int, Tuple[float, float]]) -> Dict[int, Tuple[float, float]]:
        """
        Runs the Predictive HKPSO using future scenarios.
        Returns: {uav_id: (new_x, new_y)}
        """
        if not scenarios or not current_uav_positions:
            return current_uav_positions
            
        uav_ids = list(current_uav_positions.keys())
        current_coords = [current_uav_positions[uid] for uid in uav_ids]
        
        # Predict future user positions
        future_users = self.extract_expected_user_positions(scenarios)
        
        # Optimize using HKPSO
        best_coords = self.hkpso.optimize(future_users, current_coords)
        
        # Map back to UAV IDs
        plan = {}
        for i, uid in enumerate(uav_ids):
            if i < len(best_coords):
                plan[uid] = best_coords[i]
            else:
                plan[uid] = current_coords[i]
                
        return plan
