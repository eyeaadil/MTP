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
        Identify the UAVs closest to the probability-weighted hotspot centroid.
        These UAVs are expected to bear the heaviest traffic load.
        """
        if not scenarios or not uavs:
            return []

        # Probability-weighted centroid of all hotspot locations
        total_prob = sum(s.probability for s in scenarios)
        if total_prob <= 0:
            return []

        cx = sum(s.hotspot_location[0] * s.probability for s in scenarios) / total_prob
        cy = sum(s.hotspot_location[1] * s.probability for s in scenarios) / total_prob

        # Rank UAVs by distance to centroid
        ranked = sorted(uavs, key=lambda u: math.hypot(u.x - cx, u.y - cy))
        return [u.uav_id for u in ranked[:top_k]]

    @staticmethod
    def get_expected_demand_per_uav(scenarios: List[Scenario],
                                    uavs: List) -> Dict[int, float]:
        """
        Estimate per-UAV expected task demand based on scenario-weighted
        hotspot proximity. UAVs closer to the predicted hotspot centroid
        receive a higher share of the forecasted demand.
        """
        if not scenarios or not uavs:
            return {}

        # Scenario-weighted average demand
        total_prob = sum(s.probability for s in scenarios)
        if total_prob <= 0:
            return {u.uav_id: 0.0 for u in uavs}

        avg_demand = sum(
            s.probability * (sum(s.task_demand) / max(1, len(s.task_demand)))
            for s in scenarios
        ) / total_prob

        # Probability-weighted hotspot centroid
        cx = sum(s.hotspot_location[0] * s.probability for s in scenarios) / total_prob
        cy = sum(s.hotspot_location[1] * s.probability for s in scenarios) / total_prob

        # Inverse-distance weighting: closer UAVs get more demand
        distances = {u.uav_id: max(1.0, math.hypot(u.x - cx, u.y - cy))
                     for u in uavs}
        inv_sum = sum(1.0 / d for d in distances.values())

        demand_per_uav = {}
        for u in uavs:
            weight = (1.0 / distances[u.uav_id]) / inv_sum
            demand_per_uav[u.uav_id] = avg_demand * weight * len(uavs)

        return demand_per_uav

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
