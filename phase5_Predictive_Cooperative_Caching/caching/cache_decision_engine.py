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

from typing import Dict, List, Optional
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

    def derive_popularity_from_scenarios(self, scenarios: List) -> Dict[str, float]:
        """Calculate expected popularity using Phase 4 scenario probabilities."""
        expected_pop = defaultdict(float)
        for sc in scenarios:
            for svc_name, counts in sc.service_popularity.items():
                # Expected value = Probability * Predicted Demand
                max_demand = max(counts) if counts else 0
                expected_pop[svc_name] += (sc.probability * max_demand)
        return dict(expected_pop)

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
        for svc_name, _pop in ranked:
            size = self.service_sizes.get(svc_name, 1.0)
            candidates = [uid for uid in coverage if used[uid] + size <= caps[uid]]
            if not candidates:
                continue
            
            if closest_uav_id is not None and closest_uav_id in candidates:
                target = closest_uav_id
            else:
                target = min(candidates, key=lambda uid: used[uid])
                
            coverage[target].append(svc_name)
            used[target] += size

        # Pass 2 — replicate the hottest services into leftover capacity.
        # Leave a 10% reactive buffer so the cache isn't 100% full, allowing new viral
        # content to be admitted reactively without forcing immediate evictions.
        for svc_name, pop in ranked:
            if pop <= 0.0:
                break
            size = self.service_sizes.get(svc_name, 1.0)
            for uid in coverage:
                if (svc_name not in coverage[uid] and svc_name not in replicas[uid]
                        and used[uid] + size <= caps[uid] * 0.90):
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
            evictable.sort(key=lambda s: (expected_pop.get(s, 0.0), cache.services[s].get('last_accessed', 0)))  # weakest first, break ties with LRU

            for svc in planned_cov:
                if cache.has_service(svc):
                    continue
                size = self.service_sizes.get(svc, 1.0)
                while (cache.get_used_capacity() + size > cache.capacity_gb) and evictable:
                    victim = evictable[0]
                    if expected_pop.get(victim, 0.0) >= expected_pop.get(svc, 0.0):
                        break  # victim is at least as valuable — keep it
                    cache.remove_service(evictable.pop(0))
                if cache.get_used_capacity() + size <= cache.capacity_gb:
                    cache.add_service(svc, size)

            for svc in replicas.get(cache.uav_id, []):
                size = self.service_sizes.get(svc, 1.0)
                if (not cache.has_service(svc)
                        and cache.get_used_capacity() + size <= cache.capacity_gb):
                    cache.add_service(svc, size)
