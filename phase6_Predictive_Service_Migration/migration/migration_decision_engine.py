"""
Migration Decision Engine
=========================
Analyzes Phase 4 future scenarios to identify which UAVs will be overloaded
and which services should be migrated to balance load proactively.

Uses scenario-weighted expected demand per UAV to make placement decisions
that minimise total relay penalties across the predicted traffic mixture.
"""

import math
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario  # type: ignore[import]
from .migration_manager import ServiceRegistry


class MigrationDecisionEngine:
    """Scenario-driven migration intelligence."""

    @staticmethod
    def identify_hotspot_uavs(scenarios: List[Scenario],
                              uavs: List, top_k: int = 2) -> List[int]:
        """
        Identify the UAVs with the highest expected demand based on 
        multimodal scenario probabilities.
        """
        if not scenarios or not uavs:
            return []
            
        expected_demand = MigrationDecisionEngine.get_expected_demand_per_uav(scenarios, uavs)
        ranked = sorted(uavs, key=lambda u: expected_demand.get(u.uav_id, 0.0), reverse=True)
        return [u.uav_id for u in ranked[:top_k]]

    @staticmethod
    def get_expected_demand_per_uav(scenarios: List[Scenario],
                                    uavs: List) -> Dict[int, float]:
        """
        Estimate per-UAV expected task demand based on scenario-weighted
        hotspot proximity. Avoids centroid-averaging to support multimodal futures.
        """
        import numpy as np
        expected_demand_per_uav = {u.uav_id: 0.0 for u in uavs}
        if not scenarios or not uavs:
            return expected_demand_per_uav

        for sc in scenarios:
            # Calculate distances to THIS specific scenario's hotspot (using 3D math, assuming user z=0)
            hx, hy = sc.hotspot_location
            distances = {u.uav_id: max(1.0, math.sqrt((u.x - hx)**2 + (u.y - hy)**2 + (u.z)**2)) for u in uavs}
            inv_sum = sum(1.0 / d for d in distances.values())
            
            # Determine demand weight for this scenario
            avg_demand = float(np.mean(sc.task_demand)) if hasattr(sc, 'task_demand') and sc.task_demand else 0.0
            
            for u in uavs:
                weight = (1.0 / distances[u.uav_id]) / inv_sum
                scenario_uav_demand = avg_demand * weight * len(uavs)
                # Add weighted by scenario probability
                expected_demand_per_uav[u.uav_id] += (scenario_uav_demand * sc.probability)
                
        return expected_demand_per_uav

    @staticmethod
    def identify_overloaded_uavs(registry: ServiceRegistry,
                                  expected_demand: Dict[int, float],
                                  threshold_ratio: float = 1.3) -> List[int]:
        """
        UAVs whose expected demand exceeds the fair-share average by
        threshold_ratio are candidates for offloading services.
        """
        if not expected_demand:
            return []
        avg_demand = sum(expected_demand.values()) / len(expected_demand)
        return [uid for uid, dem in expected_demand.items()
                if dem > avg_demand * threshold_ratio]

    @staticmethod
    def identify_underloaded_uavs(expected_demand: Dict[int, float],
                                   threshold_ratio: float = 0.7) -> List[int]:
        """UAVs with below-average expected demand — good migration targets."""
        if not expected_demand:
            return []
        avg_demand = sum(expected_demand.values()) / len(expected_demand)
        return [uid for uid, dem in expected_demand.items()
                if dem < avg_demand * threshold_ratio]
