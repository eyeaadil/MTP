"""
Migration Optimizer
===================
Generates multi-service migration plans that redistribute services from
overloaded UAVs to underloaded ones, using scenario-driven demand forecasts.

The optimizer applies a cost-benefit filter: a migration is only scheduled
when the expected relay-penalty savings over the forecast horizon exceed
the one-time transfer cost.
"""

from typing import List, Dict, Tuple
from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario  # type: ignore[import]
from .migration_manager import ServiceRegistry
from .migration_decision_engine import MigrationDecisionEngine
from .migration_cost import MigrationCostModel

from models.service import SERVICE_CATALOG  # type: ignore[import]
SERVICE_SIZES = {name: svc.storage_requirement / 1024.0
                 for name, svc in SERVICE_CATALOG.items()}


class MigrationOptimizer:
    """Builds and returns a scenario-optimal migration plan."""

    # Minimum relay-penalty savings (seconds) to justify a migration
    MIN_BENEFIT_THRESHOLD = 0.5

    @staticmethod
    def generate_migration_plan(registry: ServiceRegistry,
                                scenarios: List[Scenario],
                                uavs: List,
                                max_migrations: int = 5) -> Dict[str, Tuple[int, int]]:
        """
        Generate a plan mapping service_name → (source_uav, target_uav).

        Strategy:
        1. Compute expected demand per UAV from scenarios.
        2. Identify overloaded UAVs (demand > 1.3× average).
        3. For each overloaded UAV, pick the services with the largest
           containers (highest migration benefit) and move them to
           the least-loaded underloaded UAV.
        4. Cap at max_migrations to limit transfer overhead.
        """
        plan: Dict[str, Tuple[int, int]] = {}

        if not scenarios or not uavs:
            return plan

        expected_demand = MigrationDecisionEngine.get_expected_demand_per_uav(
            scenarios, uavs
        )
        overloaded = MigrationDecisionEngine.identify_overloaded_uavs(
            registry, expected_demand
        )
        underloaded = MigrationDecisionEngine.identify_underloaded_uavs(
            expected_demand
        )

        if not overloaded or not underloaded:
            return plan

        # Sort underloaded by ascending expected demand (least loaded first)
        underloaded_sorted = sorted(underloaded,
                                     key=lambda uid: expected_demand.get(uid, 0.0))

        migrations_done = 0
        for src_uav in overloaded:
            if migrations_done >= max_migrations:
                break

            svcs_on_src = registry.get_services_on_uav(src_uav)
            if not svcs_on_src:
                continue

            # Prioritise moving the largest services (most relay savings per migration)
            sorted_svcs = sorted(svcs_on_src.keys(),
                                  key=lambda s: SERVICE_SIZES.get(s, 0.0),
                                  reverse=True)

            for svc_name in sorted_svcs:
                if migrations_done >= max_migrations:
                    break
                if svc_name in plan:
                    continue  # already scheduled

                # Cost-benefit check
                size_gb = SERVICE_SIZES.get(svc_name, 1.0)
                transfer_cost = MigrationCostModel.calculate_transfer_delay(size_gb)

                # Pick the least-loaded target UAV that doesn't already host this service
                target_uav = None
                for tgt in underloaded_sorted:
                    if tgt != src_uav and not registry.get_service_location(svc_name) == tgt:
                        src_demand = expected_demand.get(src_uav, 0)
                        tgt_demand = expected_demand.get(tgt, 0)
                        expected_requests_saved = src_demand - tgt_demand 
                        estimated_benefit_seconds = expected_requests_saved * 0.02 # Assuming 20ms mesh penalty saved per request
                        
                        if estimated_benefit_seconds < (transfer_cost + MigrationOptimizer.MIN_BENEFIT_THRESHOLD):
                            continue # Skip this target, the transfer downtime is worse than the relay penalty
                            
                        target_uav = tgt
                        break

                if target_uav is None:
                    continue

                plan[svc_name] = (src_uav, target_uav)
                migrations_done += 1

        return plan
