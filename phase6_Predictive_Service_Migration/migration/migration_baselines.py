"""
Migration Baselines
===================
Wraps the Phase 1/2 Simulation Environment to test different service
migration policies: No Migration, Random, Reactive, and Predictive.

Synchronized with the current Phase 1 pipeline:
  - tasks enter the UAV's comm_queue via add_task() and must pass through
    process_communications() before process_tasks() (both return tuples of
    (completed, dropped)),
  - Phase 1 dynamics are reproduced each slot (hotspot evolution, NHPP
    arrival rate, user mobility + re-association),
  - all task streams are drawn from seeded RNGs so every migration method
    sees the *identical* workload (fair comparison).

Migration semantics:
  - LOCAL execution: task is processed on the user's associated UAV if it
    hosts the required service → normal pipeline delay.
  - REMOTE execution: task is forwarded to the UAV hosting the service via
    the mesh network → adds a distance-proportional relay penalty.
  - Migration moves a service container from one UAV to another, reducing
    future relay penalties for users near the destination UAV.
"""

import math
import random
import numpy as np
from collections import defaultdict
from typing import Dict

try:
    import config
except ImportError:
    pass

from phase2_Digital_Twin.main import TwinSimulationEnvironment  # type: ignore[import]
from simulator.communication import compute_raw_upload_time, compute_distance_3d      # type: ignore[import]
from simulator.association import associate_users_to_uavs         # type: ignore[import]

from .migration_manager import ServiceInstance, ServiceRegistry
from .migration_cost import MigrationCostModel
from .migration_optimizer import MigrationOptimizer
from .migration_repository import MigrationRepository

from models.service import SERVICE_CATALOG, SERVICE_NAMES  # type: ignore[import]
SERVICE_SIZES = {name: svc.storage_requirement / 1024.0 for name, svc in SERVICE_CATALOG.items()}


# ── Relay model constants ────────────────────────────────────────────────
# When a task must be forwarded to a remote UAV via the mesh network,
# the penalty scales with inter-UAV distance (realistic free-space relay).
# Values calibrated from IEEE MEC literature: UAV-to-UAV mesh relay adds
# ~50-100ms base overhead plus propagation delay over multi-hop links.
RELAY_BASE_MS   = 50.0     # fixed mesh protocol overhead (ms)
RELAY_PER_KM_MS = 80.0     # propagation + store-and-forward per km
MAX_RELAY_MS    = 800.0    # cap (avoids absurd values on large areas)


def _relay_penalty(user, local_uav, remote_uav) -> float:
    """Distance-proportional relay delay (seconds) for mesh forwarding."""
    d_local  = compute_distance_3d(user, local_uav)
    d_remote = math.sqrt((local_uav.x - remote_uav.x)**2 + (local_uav.y - remote_uav.y)**2 + (local_uav.z - remote_uav.z)**2)
    total_m  = d_local + d_remote  # metres
    penalty_ms = RELAY_BASE_MS + RELAY_PER_KM_MS * (total_m / 1000.0)
    return min(penalty_ms, MAX_RELAY_MS) / 1000.0  # → seconds


class MigrationSimulationWrapper:
    """Wraps the Twin Simulation to test service migration strategies."""

    WARMUP_SLOTS     = 10   # observe before first predictive replan
    REPLAN_INTERVAL  = 10   # slots between predictive replans

    def __init__(self, num_users: int, method: str, scenarios: list = None,
                 seed: int = None):
        self.num_users = num_users
        self.method = method
        self.scenarios = scenarios or []
        self.seed = seed or config.RANDOM_SEED

        # ── Seed ALL random streams so every method sees identical workload ──
        random.seed(self.seed)
        np.random.seed(self.seed)

        self.env = TwinSimulationEnvironment(num_users=num_users, seed=self.seed)
        self.env.create_users()
        self.env.create_uavs()
        associate_users_to_uavs(self.env.users, self.env.uavs)

        self.registry = ServiceRegistry()
        self.repo     = MigrationRepository()
        self.dropped_tasks = []

        # Active migration tracking: {uav_id: migration_dict or None}
        self.active_migrations = {uav.uav_id: None for uav in self.env.uavs}
        self.migration_locks = {}

        # ── Relay penalty tracker (Predictive only) ──────────────────────
        # Tracks total relay seconds per (service, requesting_uav) pair.
        # The Predictive method uses this to decide WHERE to migrate.
        self.relay_tracker: Dict[str, Dict[int, float]] = defaultdict(
            lambda: defaultdict(float)
        )

        # ── Initial service placement ────────────────────────────────────
        # Distribute services round-robin across UAVs (worst-case for any
        # single-UAV hotspot scenario — services are spread out, forcing
        # remote access for many requests).
        uav_ids = [u.uav_id for u in self.env.uavs]
        for i, svc_name in enumerate(SERVICE_SIZES.keys()):
            host_uav = uav_ids[i % len(uav_ids)]
            size = SERVICE_SIZES[svc_name]
            instance = ServiceInstance(
                service_name=svc_name, host_uav=host_uav, container_size_gb=size
            )
            self.registry.register_service(instance)

        # ── Predictive pre-planning (scenario-driven) ────────────────────
        if method == "Predictive" and self.scenarios:
            self._run_predictive_plan(time_slot=0)

    # ── Service assignment ───────────────────────────────────────────────

    def _assign_service(self, task, user, t: int) -> None:
        """Draw a service from a Zipf distribution (matches Phase 5)."""
        alpha = 1.2
        n = len(SERVICE_NAMES)
        ranks = np.arange(1, n + 1)
        probs = 1.0 / (ranks ** alpha)
        probs /= probs.sum()
        idx = self.env.rng.choice(n, p=probs)
        service = SERVICE_NAMES[idx]
        task.service_type = service
        task.cpu_cycles = SERVICE_CATALOG[service].cpu_requirement

    # ── Slot dynamics (mirrors Phase 1/5) ────────────────────────────────

    def _slot_lambda(self, t: int) -> float:
        """NHPP arrival rate with daily trend + flash crowd spikes."""
        return config.get_dynamic_arrival_rate(t)

    # ── Migration mechanics ──────────────────────────────────────────────

    def _start_migration(self, service_name: str, from_uav: int, to_uav: int,
                         time_slot: int) -> None:
        """Begin a migration transfer (occupies the source UAV's link)."""
        if self.active_migrations.get(from_uav) is not None:
            return  # already migrating — skip
        size_gb = SERVICE_SIZES.get(service_name, 1.0)
        delay = MigrationCostModel.calculate_transfer_delay(size_gb)
        
        lock_slots = math.ceil(delay / config.TIME_SLOT_DURATION)
        self.migration_locks[service_name] = time_slot + lock_slots
        
        self.repo.record_migration(time_slot, service_name, from_uav, to_uav, size_gb)
        self.active_migrations[from_uav] = {
            "service": service_name,
            "remaining_delay": delay,
            "to_uav": to_uav,
        }

    def _process_migrations(self, t: int) -> None:
        """Advance in-flight migrations by 1 slot and complete if ready."""
        for uav_id in list(self.active_migrations.keys()):
            mig = self.active_migrations[uav_id]
            if mig is not None:
                mig["remaining_delay"] -= 1.0
                if mig["remaining_delay"] <= 0:
                    self.registry.move_service(mig["service"], mig["to_uav"], current_time=t)
                    self.active_migrations[uav_id] = None

    # ── Predictive replanning ────────────────────────────────────────────

    def _run_predictive_plan(self, time_slot: int):
        plan = MigrationOptimizer.generate_migration_plan(
            self.registry, self.scenarios, self.env.uavs, current_time=time_slot,
            current_users=len(self.env.users)
        )
        for svc_name, (src, tgt) in plan.items():
            self._start_migration(svc_name, src, tgt, time_slot)

    # ── Reactive migration logic ─────────────────────────────────────────

    def _reactive_check(self, t: int) -> None:
        """Reactive: migrate a service away from overloaded UAVs."""
        for uav in self.env.uavs:
            cpu_proxy = min(1.0, len(uav.task_queue) / 10.0)
            if cpu_proxy > 0.60 and self.active_migrations[uav.uav_id] is None:
                svcs = self.registry.get_services_on_uav(uav.uav_id)
                if not svcs:
                    continue
                # Pick the service with the most instances on this UAV
                svc_to_move = max(svcs.keys(), key=lambda s: svcs[s].active_users)
                # Target: least loaded UAV
                candidates = [u for u in self.env.uavs
                              if u.uav_id != uav.uav_id
                              and self.active_migrations[u.uav_id] is None]
                if candidates:
                    target = min(candidates, key=lambda u: len(u.task_queue))
                    self._start_migration(svc_to_move, uav.uav_id,
                                          target.uav_id, t)

    def _random_migration(self, t: int) -> None:
        """Random: 10% chance per UAV per check to migrate a random service."""
        for uav in self.env.uavs:
            if random.random() < 0.1 and self.active_migrations[uav.uav_id] is None:
                svcs = self.registry.get_services_on_uav(uav.uav_id)
                if svcs:
                    svc_to_move = random.choice(list(svcs.keys()))
                    target = random.choice(
                        [u.uav_id for u in self.env.uavs if u.uav_id != uav.uav_id]
                    )
                    self._start_migration(svc_to_move, uav.uav_id, target, t)

    # ── Load balance metric ──────────────────────────────────────────────

    def get_jain_fairness(self) -> float:
        """Jain's Fairness Index of UAV queue lengths (1.0 = perfectly balanced)."""
        loads = np.array([len(uav.task_queue) for uav in self.env.uavs], dtype=float)
        if loads.sum() == 0:
            return 1.0
        n = len(loads)
        return float((loads.sum() ** 2) / (n * (loads ** 2).sum()))

    # ── Main simulation loop ─────────────────────────────────────────────

    def run(self) -> dict:
        """Run the full simulation and return summary metrics."""
        self.env.all_tasks = []
        self.env.task_counter = 0
        self.dropped_tasks = []

        congestion_instances = 0
        fairness_samples = []

        for t in range(config.SIMULATION_TIME):
            # 1. Advance in-flight migrations
            self._process_migrations(t)

            # 2. Update hotspots and user mobility
            self.env.update_hotspots(t)
            base_lambda = self._slot_lambda(t)

            # 3. Generate tasks and route to host UAVs
            for user in self.env.users:
                user.move(config.AREA_X, config.AREA_Y, self.env.hotspots)
                user.task_arrival_rate = max(
                    0.01, base_lambda * self.env.rng.uniform(0.8, 1.2)
                )
                n_tasks = self.env.rng.poisson(user.task_arrival_rate)
                if n_tasks == 0:
                    continue

                # Re-associate to nearest UAV after movement
                distances = [
                    (u.uav_id, compute_distance_3d(user, u))
                    for u in self.env.uavs
                ]
                user.associated_uav = min(distances, key=lambda x: x[1])[0]
                local_uav = self.env.uavs[user.associated_uav]

                for _ in range(n_tasks):
                    task = self.env.generate_task(user, t)
                    self._assign_service(task, user, t)

                    service_name = task.service_type
                    host_uav_id = self.registry.get_service_location(service_name)
                    if host_uav_id is None:
                        host_uav_id = user.associated_uav

                    task.assigned_uav = host_uav_id
                    target_uav = self.env.uavs[host_uav_id]

                    # Compute mesh relay penalty if service is remote
                    relay = 0.0
                    if host_uav_id != user.associated_uav:
                        relay = _relay_penalty(user, local_uav, target_uav)
                        # Track relay penalty for Predictive replanning
                        if self.method == "Predictive":
                            self.relay_tracker[service_name][user.associated_uav] += relay

                    # Store relay penalty for later addition to total delay
                    task.relay_delay = relay

                    if task.service_type in self.migration_locks and t < self.migration_locks[task.service_type]:
                        task.migration_delay = MigrationCostModel.calculate_transfer_delay(SERVICE_SIZES.get(task.service_type, 1.0))
                    else:
                        task.migration_delay = 0.0

                    target_uav.add_task(task)
                    user.record_request({
                        "time_slot": t,
                        "service": task.service_type,
                        "task_id": task.task_id,
                    })

            # 4. Process communications (upload stage)
            for uav in self.env.uavs:
                uav.current_interference = 0.0
                uav.current_sinr = 20.0
                _, dropped_comm = uav.process_communications(t)
                self.dropped_tasks.extend(dropped_comm)

            # 5. Process computation (compute stage)
            for uav in self.env.uavs:
                processed, dropped_comp = uav.process_tasks(t)
                # Add relay and migration penalty to the delay of processed tasks
                for task in processed + dropped_comp:
                    relay = getattr(task, 'relay_delay', 0.0)
                    mig_delay = getattr(task, 'migration_delay', 0.0)
                    if relay > 0 or mig_delay > 0:
                        task.communication_delay += (relay + mig_delay)
                        task.compute_total_delay()
                self.env.all_tasks.extend(processed)
                self.dropped_tasks.extend(dropped_comp)

            # 6. Congestion detection
            for uav in self.env.uavs:
                cpu_proxy = min(1.0, len(uav.task_queue) / 10.0)
                if cpu_proxy > 0.85:
                    congestion_instances += 1

            # 7. Periodic migration triggers
            if t % 5 == 0 and t > 0:
                if self.method == "Reactive":
                    self._reactive_check(t)
                elif self.method == "Random":
                    self._random_migration(t)
                elif self.method == "Predictive" and self.scenarios:
                    # ADD THIS LINE: Always protect the node with Reactive fallback
                    self._reactive_check(t)
                    
                    # Periodic scenario-driven replanning
                    if t >= self.WARMUP_SLOTS and \
                       (t - self.WARMUP_SLOTS) % self.REPLAN_INTERVAL == 0:
                        self._run_predictive_plan(t)

            # 8. Record load balance
            fairness_samples.append(self.get_jain_fairness())

        # Include dropped tasks in all_tasks for delay accounting
        self.env.all_tasks.extend(self.dropped_tasks)

        # Build summary
        summary = self.repo.get_summary()
        summary["congestion_instances"] = congestion_instances
        summary["avg_jain_fairness"] = float(np.mean(fairness_samples))
        return summary
"""
Phase 6 — Predictive Service Migration Baselines
"""
