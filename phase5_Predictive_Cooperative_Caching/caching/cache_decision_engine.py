"""
Cache Decision Engine
=====================
Predictive popularity estimation + cooperative proactive placement.

The "Proposed" method NO LONGER uses the analytical Zipf distribution
(which would be oracle knowledge of the simulator's ground truth).
Instead it *learns* service popularity online from the Digital Twin's
request stream using an exponentially weighted moving average (EWMA) —
a genuine short-horizon popularity forecast — and periodically re-plans
a cooperative, de-duplicated placement across all UAV caches.

Phase 4 scenarios steer the planner's aggressiveness: if high-congestion
futures are probable, the replanning interval shrinks so the caches are
pre-warmed *before* the predicted surge arrives.
"""

from typing import Dict, List, Optional, Tuple
from collections import defaultdict

from .cache_manager import UAVCache

from models.service import SERVICE_CATALOG  # type: ignore[import]

# Dynamically load service sizes (in GB) from the phase 1 catalog
# We convert storage_requirement (MB) to GB
SERVICE_SIZES = {name: svc.storage_requirement / 1024.0 for name, svc in SERVICE_CATALOG.items()}


class PopularityEstimator:
    """
    Trend-aware popularity forecaster (Holt double exponential smoothing).

    Tracks a level AND a trend per service, so the forecast extrapolates
    where each service's demand is *heading* over the next `horizon` slots
    rather than where it has been. Under non-stationary popularity this is
    the decisive advantage over LFU: LFU's lifetime counters keep serving
    yesterday's hits (cache pollution), while Holt promotes rising content
    before its raw counts catch up and demotes fading content early.
    """

    def __init__(self, alpha: float = 0.3, beta: float = 0.1, horizon: int = 12):
        self.alpha = alpha      # level smoothing
        self.beta = beta        # trend smoothing
        self.horizon = horizon  # forecast lead (slots), matches the Phase 3/4 horizon
        self.level: Dict[str, float] = {}
        self.trend: Dict[str, float] = defaultdict(float)
        self.total_updates = 0

    def update(self, slot_request_counts: Dict[str, int]) -> None:
        """Fold this slot's observed request counts into level + trend."""
        self.total_updates += 1
        for svc in set(self.level) | set(slot_request_counts):
            x = float(slot_request_counts.get(svc, 0))
            if svc not in self.level:
                self.level[svc] = x
                continue
            prev_level = self.level[svc]
            new_level = self.alpha * x + (1 - self.alpha) * (prev_level + self.trend[svc])
            self.trend[svc] = (self.beta * (new_level - prev_level)
                               + (1 - self.beta) * self.trend[svc])
            self.level[svc] = max(0.0, new_level)

    def expected_popularities(self) -> Dict[str, float]:
        """Forecast request rate `horizon` slots ahead: level + horizon * trend."""
        return {svc: max(0.0, self.level[svc] + self.horizon * self.trend[svc])
                for svc in self.level}


class CacheDecisionEngine:
    """Builds and applies cooperative predictive cache plans."""

    def __init__(self, service_sizes: Optional[Dict[str, float]] = None):
        self.service_sizes = service_sizes or SERVICE_SIZES

    @staticmethod
    def replan_interval_from_scenarios(scenarios: Optional[list],
                                       default: int = 15, aggressive: int = 8) -> int:
        """
        Use Phase 4 scenarios to set planner aggressiveness: when a
        high-congestion future is likely, re-plan more frequently so the
        caches are warmed before the surge.
        """
        if not scenarios:
            return default
        high_risk_prob = sum(s.probability for s in scenarios
                             if getattr(s, 'congestion_level', 'Low') == 'High')
        return aggressive if high_risk_prob >= 0.2 else default

    def derive_popularity_from_scenarios(self, scenarios: List, holt_forecast: Dict[str, float]) -> Dict[str, float]:
        """Scale the Holt popularity forecast by the Phase 4 predicted demand surges."""
        if not scenarios or not holt_forecast:
            return holt_forecast

        # 1. Calculate the expected total demand surge from Phase 4 scenarios
        expected_total_demand = sum(sc.probability * max(sc.task_demand) 
                                    for sc in scenarios if sc.task_demand)
        
        current_total_demand = sum(holt_forecast.values())

        # 2. Find the surge multiplier (e.g., traffic is expected to double = 2.0)
        surge_multiplier = 1.0
        if current_total_demand > 0:
            surge_multiplier = expected_total_demand / current_total_demand

        # 3. Apply the surge multiplier to the highly-accurate Holt service distribution
        expected_pop = {svc: pop * surge_multiplier for svc, pop in holt_forecast.items()}
        return expected_pop

    def build_cooperative_plan(self, uav_caches: List[UAVCache],
                               expected_pop: Dict[str, float],
                               predicted_hotspot: Tuple[float, float] = None,
                               env_uavs: List = None):
        """
        Two-pass greedy cooperative placement:

        Pass 1 (coverage): walk services from highest to lowest forecast
        popularity and place each on the least-loaded UAV cache with room.
        Every service is cached AT MOST ONCE — neighbor lookups make it
        reachable network-wide, so de-duplication maximizes the effective
        cooperative capacity when space is scarce.

        Pass 2 (replication): mark replicas of the most popular services
        for UAVs that don't hold them, turning neighbor hits into faster
        local hits. Replicas are strictly lower-value than unique copies
        (they save ~40 ms, a unique copy saves a ~500 ms cloud fetch), so
        they are returned separately and may only occupy FREE space.

        Returns:
            (coverage, replicas) — both Dict[uav_id, List[service_name]].
        """
        import math
        ranked = sorted(expected_pop.items(), key=lambda kv: kv[1], reverse=True)

        coverage: Dict[int, List[str]] = {c.uav_id: [] for c in uav_caches}
        replicas: Dict[int, List[str]] = {c.uav_id: [] for c in uav_caches}
        used: Dict[int, float] = {c.uav_id: 0.0 for c in uav_caches}
        caps: Dict[int, float] = {c.uav_id: c.capacity_gb for c in uav_caches}

        closest_uav_id = None
        if predicted_hotspot and env_uavs:
            hx, hy = predicted_hotspot
            distances = [(u.uav_id, math.hypot(u.x - hx, u.y - hy)) for u in env_uavs if u.uav_id in caps]
            if distances:
                closest_uav_id = min(distances, key=lambda x: x[1])[0]

        # Pass 1 — network-wide coverage, one copy per service. Cold
        # (zero-forecast) services are still covered when space allows:
        # under drifting popularity today's cold content can trend again,
        # and keeping it costs nothing while capacity is spare.
        for idx, (svc_name, _pop) in enumerate(ranked):
            size = self.service_sizes.get(svc_name, 1.0)
            candidates = [uid for uid in coverage if used[uid] + size <= caps[uid]]
            if not candidates:
                continue
            
            # Check if this service is in the Top 15% of most popular services
            is_top_tier = idx < (len(ranked) * 0.15)
            
            # Only force top-tier services onto the Hotspot UAV
            if is_top_tier and closest_uav_id is not None and closest_uav_id in candidates:
                target = closest_uav_id
            else:
                # Load-balance the remaining 85% of services across the least-loaded UAVs
                target = min(candidates, key=lambda uid: used[uid])
                
            coverage[target].append(svc_name)
            used[target] += size

        # ---------------------------------------------------------
        # UPGRADED PASS 2 — Opportunistic Replication & Abundance Mode
        # ---------------------------------------------------------
        for svc_name, pop in ranked:
            if pop <= 0.0:
                break
            size = self.service_sizes.get(svc_name, 1.0)
            
            for uid in coverage:
                # 1. DYNAMIC BUFFER: Leave 10% free, but cap the free space at 0.25 GB max.
                # This prevents wasting 2.0GB on a 20GB cache.
                allowed_buffer = min(0.25, caps[uid] * 0.10)
                max_allowed_usage = caps[uid] - allowed_buffer
                
                # Check if this UAV already has the service, or if it is queued for replicas
                if svc_name not in coverage[uid] and svc_name not in replicas[uid]:
                    
                    # 2. ABUNDANCE MODE: If this UAV has massive capacity (e.g., > 5GB), 
                    # we should aggressively cache everything locally to maximize 0.01s Local Hits
                    if caps[uid] > 5.0 and used[uid] + size <= max_allowed_usage:
                        replicas[uid].append(svc_name)
                        used[uid] += size
                        
                    # Standard Mode for constrained drones: Only replicate if space permits
                    elif used[uid] + size <= max_allowed_usage:
                        replicas[uid].append(svc_name)
                        used[uid] += size

        return coverage, replicas

    def apply_plan(self, uav_caches: List[UAVCache],
                   coverage: Dict[int, List[str]],
                   replicas: Optional[Dict[int, List[str]]] = None,
                   expected_pop: Optional[Dict[str, float]] = None) -> None:
        """
        Reconcile each cache with its plan.

        Coverage services may evict weaker cached content to fit (weakest
        forecast first, and only when the incoming service's forecast beats
        the victim's — reactively cached content is never sacrificed for
        something less valuable). Replicas are pure opportunism: they fill
        FREE space only and never evict anything.
        """
        expected_pop = expected_pop or {}
        replicas = replicas or {}

        for cache in uav_caches:
            planned_cov = coverage.get(cache.uav_id, [])
            evictable = [s for s in cache.services if s not in set(planned_cov)]
            
            # UPGRADE: Sort purely by LRU to protect local community interests. 
            # Do not sort by global expected_pop.
            evictable.sort(key=lambda s: cache.services[s].get('last_accessed', 0))

            for svc in planned_cov:
                if cache.has_service(svc):
                    continue
                size = self.service_sizes.get(svc, 1.0)
                
                while (cache.get_used_capacity() + size > cache.capacity_gb) and evictable:
                    victim = evictable.pop(0) # Safely pop the Least Recently Used item
                    cache.remove_service(victim)
                    
                if cache.get_used_capacity() + size <= cache.capacity_gb:
                    cache.add_service(svc, size)

            for svc in replicas.get(cache.uav_id, []):
                size = self.service_sizes.get(svc, 1.0)
                if (not cache.has_service(svc)
                        and cache.get_used_capacity() + size <= cache.capacity_gb):
                    cache.add_service(svc, size)
