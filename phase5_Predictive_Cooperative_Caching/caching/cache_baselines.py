"""
Cache Baselines
===============
Wraps the Phase 1/2 Simulation Environment to inject cache lookup logic,
testing Random, LRU, LFU, and the Proposed predictive method.

Synchronized with the current Phase 1 pipeline:
  - tasks enter the UAV's comm_queue via add_task() and must pass through
    process_communications() before process_tasks() (both return tuples of
    (completed, dropped)),
  - Phase 1 dynamics are reproduced each slot (hotspot evolution, NHPP
    arrival rate, user mobility + re-association),
  - all task streams are drawn from seeded RNGs so every caching method
    sees the *identical* workload (fair comparison).

Caching semantics (matches the Phase 5 design):
  - Cache HIT (local or neighbor): the service result is served directly
    from cache memory — the task BYPASSES the upload + CPU pipeline and
    completes with only its radio delay plus the small cache latency.
  - Cache MISS: the service must be fetched from the cloud (backhaul
    latency) and the task goes through the full upload + compute pipeline.
"""

import math
import random
import numpy as np
from collections import defaultdict

# Ensure config is available
try:
    import config
except ImportError:
    pass

from .cache_manager import UAVCache
from .cooperative_cache import CooperativeCacheNetwork, DELAY_CLOUD_MISS
from .cache_replacement import RandomReplacement, LRUReplacement, LFUReplacement, PredictiveReplacement
from .cache_repository import CacheRepository
from .cache_decision_engine import CacheDecisionEngine, PopularityEstimator, SERVICE_SIZES
from phase2_Digital_Twin.main import TwinSimulationEnvironment  # type: ignore[import]

from simulator.communication import compute_raw_upload_time  # type: ignore[import]


class CachingSimulationWrapper:
    """Wraps the Twin Simulation to intercept tasks and test caching."""

    WARMUP_SLOTS = 10  # slots of pure observation before the first predictive plan

    def __init__(self, num_users: int, method: str, scenarios: list = None,
                 cache_capacity_gb: float = 2.0):
        self.num_users = num_users
        self.method = method
        self.scenarios = scenarios
        self.cache_capacity_gb = cache_capacity_gb

        # Reset ALL random streams so every method replays the exact same
        # workload (mobility uses `random`, channel fading uses `np.random`,
        # arrivals/services use env.rng).
        random.seed(config.RANDOM_SEED)
        np.random.seed(config.RANDOM_SEED)

        self.env = TwinSimulationEnvironment(num_users=num_users, seed=config.RANDOM_SEED)
        self.env.create_users()
        self.env.create_uavs()

        from simulator.association import associate_users_to_uavs  # type: ignore[import]
        associate_users_to_uavs(self.env.users, self.env.uavs)

        self.uav_caches = [UAVCache(uav.uav_id, capacity_gb=cache_capacity_gb)
                           for uav in self.env.uavs]
        self.network = CooperativeCacheNetwork(self.uav_caches)

        if method == "Random":
            self.policy = RandomReplacement(seed=config.RANDOM_SEED)
        elif method == "LRU":
            self.policy = LRUReplacement()
        elif method == "LFU":
            self.policy = LFUReplacement()
        elif method == "Proposed":
            self.policy = PredictiveReplacement()
        else:
            raise ValueError(f"Unknown method {method}")

        self.repo = CacheRepository()
        self.dropped_tasks = []

        # Predictive machinery (Proposed only): learned popularity forecast +
        # scenario-steered cooperative replanning.
        self.context = {}
        self.estimator = PopularityEstimator(alpha=0.2)
        self.engine = CacheDecisionEngine()
        self.replan_interval = CacheDecisionEngine.replan_interval_from_scenarios(scenarios)

        self._build_interest_profiles()

    # ── User interest heterogeneity + non-stationary popularity ─────────

    DRIFT_INTERVAL = 25   # slots per popularity epoch
    DRIFT_STEP = 4        # ranking rotation per epoch (interest drift)
    TREND_BOOST = 0.08    # extra probability mass per trending service

    def _build_interest_profiles(self) -> None:
        """
        Model realistic content demand along two axes:

        1. Interest diversity grows with the crowd: each user belongs to one
           of G communities (G scales with the population), mixing 50%
           mainstream + 50% community-shifted Zipf preferences. Bigger
           crowds flatten the aggregate popularity and stress the caches.
        2. Popularity is NON-STATIONARY: every DRIFT_INTERVAL slots the
           global ranking rotates by DRIFT_STEP positions (interest drift)
           and two random services go "viral" (trending boost). Real
           content popularity shifts constantly — this is precisely the
           regime where reactive counters (LFU's lifetime counts, LRU's
           recency) go stale and a forecasting cache earns its advantage.

        The drift schedule is derived from fixed seeds, so every caching
        method faces the identical workload.
        """
        from models.service import SERVICE_NAMES  # type: ignore[import]

        # Model realistic content diversity: larger crowds have flatter distributions (more niche requests).
        # We scale Zipf's alpha down from 1.2 (100 users) to 0.7 (500 users).
        alpha = 1.2 - ((self.num_users - 100) / 400) * 0.5
        n = len(SERVICE_NAMES)
        ranks = np.arange(1, n + 1)
        self._zipf_base = 1.0 / (ranks ** alpha)
        self._zipf_base /= self._zipf_base.sum()

        self._num_groups = max(2, self.num_users // 50)  # 100 users -> 2, 500 -> 10
        self._service_names = list(SERVICE_NAMES)
        self._probs_cache = {}
        self.user_group = {u.user_id: int(self.env.rng.randint(0, self._num_groups))
                           for u in self.env.users}

    def _group_probs_at(self, epoch: int, group: int) -> np.ndarray:
        """Preference distribution of an interest community during an epoch."""
        key = (epoch, group)
        if key in self._probs_cache:
            return self._probs_cache[key]

        n = len(self._service_names)
        # Interest drift: the whole ranking rotates slowly over time.
        drifted = np.roll(self._zipf_base, (epoch * self.DRIFT_STEP) % n)
        community = np.roll(drifted, int(group * n / self._num_groups))
        mix = 0.5 * drifted + 0.5 * community

        # Trending events: per epoch, two services go viral network-wide.
        trend_rng = np.random.RandomState(config.RANDOM_SEED + 7919 * (epoch + 1))
        for idx in trend_rng.choice(n, size=2, replace=False):
            mix[idx] += self.TREND_BOOST
        mix /= mix.sum()

        self._probs_cache[key] = mix
        return mix

    def _assign_service(self, task, user, t: int) -> None:
        """Re-draw the task's service from the user's current interest profile."""
        from models.service import SERVICE_CATALOG  # type: ignore[import]

        probs = self._group_probs_at(t // self.DRIFT_INTERVAL,
                                     self.user_group[user.user_id])
        idx = self.env.rng.choice(len(self._service_names), p=probs)
        service = self._service_names[idx]
        task.service_type = service
        task.cpu_cycles = SERVICE_CATALOG[service].cpu_requirement

    # ── Slot dynamics (mirrors the Phase 1/2 run loop) ───────────────────

    def _slot_lambda(self, t: int) -> float:
        return config.get_dynamic_arrival_rate(t)



    def _cached_elsewhere(self, service_name: str, uav_id: int) -> bool:
        """True if the service is also held by another UAV's cache."""
        return any(c.has_service(service_name)
                   for c in self.uav_caches if c.uav_id != uav_id)

    def _insert_after_miss(self, uav_id: int, service_name: str, svc_size: float) -> None:
        """Reactive insertion on cloud miss, with policy-driven eviction."""
        local_cache = self.uav_caches[uav_id]

        if self.method == "Proposed":
            # Hybrid Coverage-Aware LRU Eviction
            planned_cov = set(self.context.get('coverage', {}).get(uav_id, []))
            
            while local_cache.get_used_capacity() + svc_size > local_cache.capacity_gb:
                if not local_cache.services:
                    break
                
                # Priority 1: Evict a duplicate (cached elsewhere) that is NOT part of our planned coverage. (Uses Local LRU)
                evictable_replicas = [s for s in local_cache.services 
                                      if s not in planned_cov and self._cached_elsewhere(s, uav_id)]
                if evictable_replicas:
                    victim = min(evictable_replicas, key=lambda s: local_cache.services[s].get('last_accessed', 0))
                else:
                    # Priority 2: Evict ANY service not in planned coverage. (Uses Local LRU)
                    evictable_any = [s for s in local_cache.services if s not in planned_cov]
                    if evictable_any:
                        victim = min(evictable_any, key=lambda s: local_cache.services[s].get('last_accessed', 0))
                    else:
                        # Priority 3: Absolute worst case, forced to evict planned coverage. (Uses Local LRU)
                        victim = min(local_cache.services.keys(), key=lambda s: local_cache.services[s].get('last_accessed', 0))
                        
                local_cache.remove_service(victim)
                
            local_cache.add_service(service_name, svc_size)
            return

        while local_cache.get_used_capacity() + svc_size > local_cache.capacity_gb:
            victim = self.policy.select_victim(local_cache, self.context)
            if victim:
                local_cache.remove_service(victim)
            else:
                break
        local_cache.add_service(service_name, svc_size)

    # ── Main loop ────────────────────────────────────────────────────────

    def run(self):
        """Runs the simulation with intercepted cache logic."""
        self.env.all_tasks = []
        self.env.task_counter = 0
        self.dropped_tasks = []

        for t in range(config.SIMULATION_TIME):
            self.env.update_hotspots(t)
            base_lambda = self._slot_lambda(t)
            slot_service_counts = defaultdict(int)

            for user in self.env.users:
                user.move(config.AREA_X, config.AREA_Y, self.env.hotspots)
                user.task_arrival_rate = max(0.01, base_lambda * self.env.rng.uniform(0.8, 1.2))
                n_tasks = self.env.rng.poisson(user.task_arrival_rate)
                if n_tasks == 0:
                    continue

                # Re-associate to the nearest UAV after movement.
                distances = [(u.uav_id, math.hypot(user.x - u.x, user.y - u.y))
                             for u in self.env.uavs]
                user.associated_uav = min(distances, key=lambda x: x[1])[0]
                uav = self.env.uavs[user.associated_uav]

                for _ in range(n_tasks):
                    task = self.env.generate_task(user, t)
                    task.assigned_uav = uav.uav_id
                    self._assign_service(task, user, t)

                    service_name = task.service_type
                    svc_size = SERVICE_SIZES.get(service_name, 1.0)
                    slot_service_counts[service_name] += 1

                    result, added_delay = self.network.resolve_request(uav.uav_id, service_name, self.env.uavs)
                    self.repo.record_result(t, result, svc_size)

                    if result in ("LocalHit", "NeighborHit"):
                        task.is_cached = True
                        task.fetch_delay = added_delay
                        uav.add_task(task)
                    else:  # CloudMiss — full pipeline + backhaul fetch latency
                        task.is_cached = False
                        task.fetch_delay = DELAY_CLOUD_MISS
                        self._insert_after_miss(uav.uav_id, service_name, svc_size)
                        uav.add_task(task)

                    user.record_request({
                        "time_slot": t,
                        "service": task.service_type,
                        "task_id": task.task_id,
                    })

            # Upload stage, then compute stage (current Phase 1 API: both
            # return (completed, dropped) tuples).
            for uav in self.env.uavs:
                uav.current_interference = 0.0
                uav.current_sinr = 20.0
                _, dropped_comm = uav.process_communications(t)
                self.dropped_tasks.extend(dropped_comm)

            for uav in self.env.uavs:
                processed, dropped_comp = uav.process_tasks(t)
                for task in processed + dropped_comp:
                    fetch = getattr(task, 'fetch_delay', 0.0)
                    if fetch:
                        task.communication_delay += fetch
                        task.compute_total_delay()
                self.env.all_tasks.extend(processed)
                self.dropped_tasks.extend(dropped_comp)

            # Predictive learning + scenario-steered cooperative replanning.
            if self.method == "Proposed":
                self.estimator.update(slot_service_counts)
                holt_forecast = self.estimator.expected_popularities()
                
                if self.scenarios:
                    self.context['expected_popularities'] = self.engine.derive_popularity_from_scenarios(self.scenarios, holt_forecast)
                else:
                    self.context['expected_popularities'] = holt_forecast
                    
                if t >= self.WARMUP_SLOTS and (t - self.WARMUP_SLOTS) % self.replan_interval == 0:
                    pred_hotspot = None
                    if self.scenarios:
                        hx = sum(sc.probability * sc.hotspot_location[0] for sc in self.scenarios if hasattr(sc, 'hotspot_location'))
                        hy = sum(sc.probability * sc.hotspot_location[1] for sc in self.scenarios if hasattr(sc, 'hotspot_location'))
                        pred_hotspot = (hx, hy)
                        
                    coverage, replicas = self.engine.build_cooperative_plan(
                        self.uav_caches, self.context['expected_popularities'],
                        predicted_hotspot=pred_hotspot, env_uavs=self.env.uavs)
                    
                    # ADD THIS LINE: Save the coverage plan to context
                    self.context['coverage'] = coverage
                    
                    self.engine.apply_plan(self.uav_caches, coverage, replicas,
                                           self.context['expected_popularities'])

        self.env.all_tasks.extend(self.dropped_tasks)
        return self.repo.get_summary()

    def get_utilization(self):
        if not self.uav_caches:
            return 0.0
        return sum(c.get_utilization_ratio() for c in self.uav_caches) / len(self.uav_caches)
