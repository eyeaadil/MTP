"""
Migration Optimizer
===================
Generates multi-service migration plans that redistribute services from
overloaded UAVs to underloaded ones, using scenario-driven demand forecasts.
"""

import math
from typing import List, Dict, Tuple
from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario
from .migration_manager import ServiceRegistry
from .migration_decision_engine import MigrationDecisionEngine
from .migration_cost import MigrationCostModel
from models.service import SERVICE_CATALOG

SERVICE_SIZES = {name: svc.storage_requirement / 1024.0 for name, svc in SERVICE_CATALOG.items()}

class MigrationOptimizer:
    # WAKE UP THE AI: Lower threshold since Delta Migration is very cheap
    MIN_BENEFIT_THRESHOLD = 0.1

    @staticmethod
    def generate_migration_plan(registry: ServiceRegistry,
                                scenarios: List[Scenario],
                                uavs: List,
                                current_time: int = 0, # <--- Added for Cooldown
                                current_users: int = 1000,
                                max_migrations: int = 1) -> Dict[str, Tuple[int, int]]:
        """
        Hybrid Multi-Target Dispersion:
        Moves services closer to the AI-predicted hotspot to minimize relay delay,
        but strictly disperses them across the closest *underloaded* UAVs to 
        prevent CPU bottlenecks at the exact hotspot epicenter.
        """
        plan = {}
        migrations_done = 0

        # GLOBAL CONGESTION CHECK: If the entire network is saturated, 
        # disable proactive mobility and yield to the Reactive safety net.
        avg_network_queue = sum(len(u.task_queue) for u in uavs) / max(1, len(uavs))
        if avg_network_queue > 5.0:
            return {} # Abort predictive migrations

        # Extract AI predictions for expected local demand
        expected_demand = MigrationDecisionEngine.get_expected_demand_per_uav(scenarios, uavs, current_users)

        # 1. PROACTIVE MOBILITY: Find the AI-predicted center of gravity (User Hotspot)
        hx = sum(sc.probability * sc.hotspot_location[0] for sc in scenarios if hasattr(sc, 'hotspot_location'))
        hy = sum(sc.probability * sc.hotspot_location[1] for sc in scenarios if hasattr(sc, 'hotspot_location'))

        # Evaluate ALL UAVs as potential sources (we want to move services currently far from the hotspot)
        for src_uav in uavs:
            src_id = src_uav.uav_id
            src_dist_to_hotspot = math.hypot(src_uav.x - hx, src_uav.y - hy)

            svcs = registry.get_services_on_uav(src_id)
            
            # Prioritize moving the largest services first (highest relay savings)
            sorted_svcs = sorted(svcs.keys(), key=lambda s: SERVICE_SIZES.get(s, 1.0), reverse=True)

            for svc_name in sorted_svcs:
                if migrations_done >= max_migrations: break
                if svc_name in plan: continue

                # 2. ANTI-THRASHING: Don't migrate if it recently moved (Cooldown of 20 slots)
                svc_instance = svcs[svc_name]
                if hasattr(svc_instance, 'last_migrated_slot') and (current_time - svc_instance.last_migrated_slot < 20):
                    continue

                size_gb = SERVICE_SIZES.get(svc_name, 1.0)
                transfer_cost = MigrationCostModel.calculate_transfer_delay(size_gb)

                best_target = None
                max_net_benefit = 0.0

                # 3. EVALUATE TARGETS (Must be physically closer to the future hotspot AND have spare CPU)
                for tgt_uav in uavs:
                    tgt_id = tgt_uav.uav_id
                    if tgt_id == src_id or registry.get_service_location(svc_name) == tgt_id:
                        continue

                    # MULTI-TARGET DISPERSION: Provide a safe buffer zone below the Reactive threshold
                    # Reactive triggers at > 6. AI must only target highly available UAVs (<= 3) to prevent ping-ponging.
                    if len(tgt_uav.task_queue) > 3:
                        continue
                        
                    # Also avoid UAVs with massively high expected future demand to proactively prevent bottlenecks
                    avg_expected_demand = sum(expected_demand.values()) / max(1, len(expected_demand))
                    if expected_demand.get(tgt_id, 0) > avg_expected_demand * 1.5:
                        continue

                    tgt_dist_to_hotspot = math.hypot(tgt_uav.x - hx, tgt_uav.y - hy)

                    # How many meters closer are we moving the service to the users?
                    distance_saved = src_dist_to_hotspot - tgt_dist_to_hotspot

                    if distance_saved <= 0:
                        continue # FAILS MOBILITY CHECK: Target is further away from users!

                    # Calculate true delay savings over the replan horizon
                    # REPLACED MATH: Make the benefit realistic so migrations trigger
                    # Assume 80% of the overloaded source's demand comes from the hotspot
                    future_requests = expected_demand.get(src_id, 0) * 0.80
                    
                    # 1 millisecond (0.001s) of relay delay saved per meter of distance closed
                    estimated_benefit_seconds = distance_saved * 0.001 * future_requests

                    # Cost-Benefit Filter
                    if estimated_benefit_seconds > (transfer_cost + MigrationOptimizer.MIN_BENEFIT_THRESHOLD):
                        net_benefit = estimated_benefit_seconds - transfer_cost
                        if net_benefit > max_net_benefit:
                            max_net_benefit = net_benefit
                            best_target = tgt_id

                if best_target is not None:
                    plan[svc_name] = (src_id, best_target)
                    migrations_done += 1

        return plan
