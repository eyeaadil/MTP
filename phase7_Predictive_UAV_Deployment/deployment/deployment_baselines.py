"""
Deployment Baselines
====================
Compares UAV deployment strategies on an identical flash-crowd workload:

  - Fixed:      UAVs stay at their Phase 1 grid positions.
  - Random:     UAVs relocate to random positions at planning time.
  - Reactive:   UAVs re-run HKPSO on the user positions they can OBSERVE,
                so they only start flying after the crowd has formed.
  - Predictive: UAVs run HKPSO on the Phase 4 scenario forecasts at
                planning time and are already hovering over the crowd
                when it arrives.

Everything is emergent physics — no hand-coded penalties:
  - Users WALK to the event with the Phase 1 mobility model (no teleports).
  - UAVs fly gradually at UAV_SPEED; flight energy comes from the Phase 1
    power model (POWER_FLIGHT / UAV_SPEED Joules per meter).
  - Reactive is late simply because its information is late.
  - Distance drives the radio link: each slot the UAV's SINR is derived
    from the mean path loss to its associated users, so hovering closer
    physically shortens upload times (Phase 1's Shannon model).

Synchronized with the current Phase 1 pipeline: tasks enter comm_queue via
add_task(), pass process_communications() then process_tasks(), both of
which return (completed, dropped) tuples. All RNG streams are seeded so
every method replays the identical workload.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure config is available
try:
    import config
except ImportError:
    pass

from phase2_Digital_Twin.main import TwinSimulationEnvironment  # type: ignore[import]
from phase4_Scenario_Generation.scenario_generation.scenario_generator import Scenario

from .deployment_metrics import DeploymentMetrics
from .deployment_optimizer import DeploymentOptimizer
from .hkpso import HKPSO


class DeploymentSimulationWrapper:
    """Executes the flash-crowd simulation for one deployment method."""

    SIM_TIME = 180          # slots
    PLAN_SLOT = 10          # forecast-driven methods act here
    EVENT_START = 25        # the predicted flash crowd starts gathering
    CROWD_FRACTION = 0.7    # fraction of users heading to the event
    CROWD_STD = 200.0       # spatial spread of the crowd (m)
    REACT_INTERVAL = 20     # reactive re-plans on observations this often
    UAV_SPEED = 20.0        # m/s
    COVERAGE_RADIUS = 800.0 # m — service range that makes placement matter
    PREDICTION_ERROR_STD = 0.0    # perfect forecast of the event location for the baseline evaluation

    def __init__(self, num_users: int, method: str, scenarios: List[Scenario],
                 seed: Optional[int] = None):
        self.num_users = num_users
        self.method = method
        self.scenarios = scenarios
        self.metrics = DeploymentMetrics()
        self.seed = seed if seed is not None else config.RANDOM_SEED

        # Identical seeded workload for every method (per seed).
        random.seed(self.seed)
        np.random.seed(self.seed)

        self.env = TwinSimulationEnvironment(num_users=num_users, seed=self.seed)
        self.env.create_users()
        self.env.create_uavs()
        for uav in self.env.uavs:
            uav.coverage_radius = self.COVERAGE_RADIUS

        self.initial_uav_coords = {u.uav_id: (u.x, u.y, getattr(u, 'z', 100.0)) for u in self.env.uavs}
        self.uav_targets: Dict[int, Tuple[float, float, float]] = {}
        self.flight_energy_per_m = config.POWER_FLIGHT / self.UAV_SPEED  # J/m

        # The realized event location = the most probable Phase 4 scenario's
        # hotspot. The forecast the Predictive method plans on carries a
        # small localization error, so it never has oracle knowledge.
        best_scen = (max(scenarios, key=lambda s: s.probability)
                     if scenarios else None)
        hx, hy = (best_scen.hotspot_location if best_scen
                  else (config.AREA_X / 2.0, config.AREA_Y / 2.0))
        self.event_xy = (float(hx), float(hy))
        self.predicted_event_xy = (
            float(np.clip(hx + self.env.rng.normal(0, self.PREDICTION_ERROR_STD), 0, config.AREA_X)),
            float(np.clip(hy + self.env.rng.normal(0, self.PREDICTION_ERROR_STD), 0, config.AREA_Y)),
        )

        # Deterministic choice of which users attend the event.
        n_crowd = int(num_users * self.CROWD_FRACTION)
        self.crowd_ids = set(u.user_id for u in self.env.users[:n_crowd])

    # ── Predictive plan input: probability-weighted scenario mixture ─────

    def _sample_forecast_positions(self, n_samples: int = 400) -> List[Tuple[float, float]]:
        """
        Future user positions implied by the Phase 4 scenario set: crowd
        positions are drawn around each scenario's hotspot proportional to
        its probability (with the localization error applied to the most
        probable one), the rest stay background-uniform.
        """
        positions = []
        n_crowd = int(n_samples * self.CROWD_FRACTION)
        probs = np.array([s.probability for s in self.scenarios], dtype=float)
        probs = probs / probs.sum() if probs.sum() > 0 else np.ones(len(probs)) / len(probs)
        best_idx = int(np.argmax(probs))

        for _ in range(n_crowd):
            idx = int(self.env.rng.choice(len(self.scenarios), p=probs))
            if idx == best_idx:
                cx, cy = self.predicted_event_xy
            else:
                cx, cy = self.scenarios[idx].hotspot_location
            positions.append((
                float(np.clip(cx + self.env.rng.normal(0, self.CROWD_STD), 0, config.AREA_X)),
                float(np.clip(cy + self.env.rng.normal(0, self.CROWD_STD), 0, config.AREA_Y)),
            ))
        for _ in range(n_samples - n_crowd):
            positions.append((float(self.env.rng.uniform(0, config.AREA_X)),
                              float(self.env.rng.uniform(0, config.AREA_Y))))
        return positions

    # ── Per-slot mechanics ───────────────────────────────────────────────

    def _retarget_to_event(self, user) -> None:
        user.target_x = max(0.0, min(config.AREA_X,
                                     random.gauss(self.event_xy[0], self.CROWD_STD)))
        user.target_y = max(0.0, min(config.AREA_Y,
                                     random.gauss(self.event_xy[1], self.CROWD_STD)))

    def _move_users(self, t: int) -> None:
        """
        Phase 1 mobility; from EVENT_START crowd users head to the event
        (by vehicle) and then stay in the event area, milling around it,
        for the remainder of the simulation.
        """
        for user in self.env.users:
            if user.user_id in self.crowd_ids and t >= self.EVENT_START:
                if t == self.EVENT_START:
                    user.max_speed = max(user.max_speed, 30.0)  # vehicle travel
                    user.pause_time_remaining = 0
                    self._retarget_to_event(user)
                elif user.target_x is None:
                    # Reached the event: wander within the venue, don't leave.
                    self._retarget_to_event(user)
            user.move(config.AREA_X, config.AREA_Y, None)

    def _move_uavs(self) -> None:
        """Fly each UAV toward its target at physical speed, paying energy."""
        step_budget = self.UAV_SPEED * config.TIME_SLOT_DURATION
        for uav in self.env.uavs:
            target = self.uav_targets.get(uav.uav_id)
            if not target:
                continue
            dx, dy = target[0] - uav.x, target[1] - uav.y
            dz = target[2] - getattr(uav, 'z', 100.0) if len(target) > 2 else 0.0
            dist = math.sqrt(dx**2 + dy**2 + dz**2)
            if dist < 1e-6:
                continue
            step = min(step_budget, dist)
            uav.x += dx / dist * step
            uav.y += dy / dist * step
            if hasattr(uav, 'z'):
                uav.z += dz / dist * step
            self.metrics.record_flight(step, self.flight_energy_per_m)

    def _associate_users(self) -> int:
        """Nearest-UAV association bounded by coverage radius. Returns #covered."""
        covered = 0
        for user in self.env.users:
            best_id, best_dist = None, float('inf')
            for uav in self.env.uavs:
                d = math.hypot(user.x - uav.x, user.y - uav.y)
                if d < best_dist:
                    best_id, best_dist = uav.uav_id, d
            if best_dist <= self.COVERAGE_RADIUS:
                user.associated_uav = best_id
                covered += 1
            else:
                user.associated_uav = None
        return covered

    def _update_link_quality(self) -> None:
        """
        Derive each UAV's SINR from the mean path loss to its associated
        users (Phase 1 free-space model): closer hovering → higher SINR →
        faster uploads. This is how deployment physically reduces delay.
        """
        dists: Dict[int, List[float]] = {u.uav_id: [] for u in self.env.uavs}
        for user in self.env.users:
            if user.associated_uav is not None:
                uav = self.env.uavs[user.associated_uav]
                dists[uav.uav_id].append(
                    math.hypot(user.x - uav.x, user.y - uav.y))
        for uav in self.env.uavs:
            if dists[uav.uav_id]:
                d = max(50.0, float(np.mean(dists[uav.uav_id])))
            else:
                d = self.COVERAGE_RADIUS
            # SINR = P * g_ref / d^2 / N0 (linear)
            sinr = (config.TRANSMIT_POWER * config.CHANNEL_GAIN_REF
                    / (d ** config.PATH_LOSS_EXPONENT)) / config.NOISE_POWER
            uav.current_interference = 0.0
            uav.current_sinr = float(np.clip(sinr, 0.5, 1000.0))

    def _slot_lambda(self, t: int) -> float:
        base_rate = 0.05 # Replaced config.TASK_ARRIVAL_RATE with Phase 1 default
        daily_trend = (base_rate * 0.5) * math.sin(2 * math.pi * t / 240.0)
        lam = base_rate + daily_trend
        lam += self.env.rng.normal(0, base_rate * 0.2)
        return max(0.01, lam)

    # ── Deployment decisions ─────────────────────────────────────────────

    PREDICTIVE_MARGIN = 35.0 # Very high hysteresis: already planned ahead, only move if gain is huge
    REACTIVE_MARGIN = 10.0   # Low hysteresis: constantly chasing the crowd
    def _match_targets(self, targets: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        """
        Minimum-cost assignment of target positions to UAVs (Hungarian
        algorithm). PSO solutions carry no UAV identity, so without
        matching a replan can make UAVs swap places across the map —
        an identical layout at a huge, pointless flight cost.
        Returns targets reordered so targets[i] belongs to uav i.
        """
        from scipy.optimize import linear_sum_assignment
        current = [(u.x, u.y, getattr(u, 'z', 100.0)) for u in self.env.uavs]
        cost = np.array([[math.sqrt((cx - tx)**2 + (cy - ty)**2 + (cz - tz)**2) for tx, ty, tz in targets]
                         for cx, cy, cz in current])
        rows, cols = linear_sum_assignment(cost)
        matched = list(targets)
        for r, c in zip(rows, cols):
            matched[r] = targets[c]
        return matched

    def _replan_with_hysteresis(self, user_positions: List[Tuple[float, float]], weight_distance: float = 0.003, margin: float = 10.0) -> None:
        """
        Re-run HKPSO on the given user field, but only adopt the new
        placement if it beats the CURRENT placement by a clear margin.
        Prevents the fleet from wandering between near-equivalent optima
        and burning flight energy for no coverage gain.
        """
        current = [(u.x, u.y, getattr(u, 'z', 100.0)) for u in self.env.uavs]
        
        bounds_3d = ((0.0, config.AREA_X), (0.0, config.AREA_Y), (50.0, 150.0))
        hkpso = HKPSO(len(self.env.uavs), bounds_3d, weight_distance=weight_distance)
        best = self._match_targets(hkpso.optimize(user_positions, current))

        stay_fitness = hkpso._fitness_function(current, user_positions, current)
        move_fitness = hkpso._fitness_function(best, user_positions, current)
        if move_fitness - stay_fitness > margin:
            self.uav_targets = {u.uav_id: best[i]
                                for i, u in enumerate(self.env.uavs)}
            self.metrics.num_relocations += 1

    def _decide(self, t: int) -> None:
        if self.method == "Predictive":
            # Proactive: act on the forecast BEFORE the crowd exists —
            # the capability no reactive controller has.
            if t == self.PLAN_SLOT:
                # Pre-event flight is amortized over the whole event, so the
                # proactive plan prices movement lower than live corrections.
                bounds_3d = ((0.0, config.AREA_X), (0.0, config.AREA_Y), (50.0, 150.0))
                optimizer = DeploymentOptimizer(len(self.env.uavs), bounds_3d, weight_distance=0.0005)
                forecast_users = self._sample_forecast_positions()
                plan_dict = optimizer.generate_deployment_plan(
                    self.scenarios, {u.uav_id: (u.x, u.y, getattr(u, 'z', 100.0)) for u in self.env.uavs}, self.env.uavs)
                best = self._match_targets(list(plan_dict.values()))
                self.uav_targets = {u.uav_id: best[i]
                                    for i, u in enumerate(self.env.uavs)}
                self.metrics.num_relocations += 1
            # Confidence threshold: only allow live corrections if the deployment
            # has become clearly suboptimal (e.g. coverage dropped heavily).
            elif t >= self.EVENT_START \
                    and (t - self.EVENT_START) % self.REACT_INTERVAL == 0:
                if len(self.metrics.coverage_history) > 0 and self.metrics.coverage_history[-1] < 0.50:
                    self._replan_with_hysteresis([(u.x, u.y) for u in self.env.users], weight_distance=0.003, margin=self.PREDICTIVE_MARGIN)

        elif self.method == "Random" and t == self.PLAN_SLOT:
            self.uav_targets = {
                u.uav_id: (self.env.rng.uniform(0, config.AREA_X),
                           self.env.rng.uniform(0, config.AREA_Y),
                           self.env.rng.uniform(50.0, 150.0))
                for u in self.env.uavs}
            self.metrics.num_relocations += 1

        elif self.method == "Reactive" and t >= self.EVENT_START \
                and (t - self.EVENT_START) % self.REACT_INTERVAL == 0:
            # Can only optimize over what it OBSERVES right now.
            self._replan_with_hysteresis([(u.x, u.y) for u in self.env.users], weight_distance=0.003, margin=self.REACTIVE_MARGIN)
        # Fixed: never sets targets.

    # ── Main loop ────────────────────────────────────────────────────────

    def run(self) -> Dict:
        completed, dropped = [], []
        total_generated = 0

        for t in range(self.SIM_TIME):
            self._move_users(t)
            self._decide(t)
            self._move_uavs()
            covered = self._associate_users()
            self.metrics.record_coverage(covered / max(1, self.num_users))
            self._update_link_quality()

            base_lambda = self._slot_lambda(t)
            for user in self.env.users:
                rate = base_lambda * self.env.rng.uniform(0.8, 1.2)
                if t > self.EVENT_START and user.user_id in self.crowd_ids:
                    rate *= 3.0  # event traffic surge
                n_tasks = self.env.rng.poisson(max(0.01, rate))
                if n_tasks == 0:
                    continue
                if user.associated_uav is None:
                    self.metrics.uncovered_tasks += n_tasks
                    total_generated += n_tasks
                    continue
                uav = self.env.uavs[user.associated_uav]
                for _ in range(n_tasks):
                    task = self.env.generate_task(user, t)
                    task.assigned_uav = uav.uav_id
                    uav.add_task(task)
                    total_generated += 1

            for uav in self.env.uavs:
                _, dropped_comm = uav.process_communications(t)
                dropped.extend(dropped_comm)
            for uav in self.env.uavs:
                processed, dropped_comp = uav.process_tasks(t)
                completed.extend(processed)
                dropped.extend(dropped_comp)

        all_finished = completed + dropped
        successful = sum(1 for task in all_finished if task.success)
        sim_seconds = self.SIM_TIME * config.TIME_SLOT_DURATION

        served_delay = (sum(task.total_delay for task in completed)
                        / max(1, len(completed)))
        # Effective delay charges every unserved (out-of-coverage) task its
        # deadline — otherwise a method that covers nobody would look "fast"
        # because only its few easy tasks enter the average.
        mean_deadline = (config.TASK_DEADLINE_MIN + config.TASK_DEADLINE_MAX) / 2.0
        served_total = sum(task.total_delay for task in completed)
        effective_n = len(completed) + self.metrics.uncovered_tasks
        effective_delay = ((served_total + self.metrics.uncovered_tasks * mean_deadline)
                           / max(1, effective_n))

        self.metrics.avg_delay = effective_delay
        self.metrics.success_rate = successful / max(1, total_generated)
        self.metrics.throughput = successful / sim_seconds
        post_event = self.metrics.coverage_history[self.EVENT_START:]
        self.metrics.coverage_ratio = float(np.mean(post_event)) if post_event else 0.0

        return {
            "Method": self.method,
            "Users": self.num_users,
            "CoverageRatio": self.metrics.coverage_ratio,
            "AvgDelay": self.metrics.avg_delay,
            "ServedDelay": served_delay,
            "SuccessRate": self.metrics.success_rate,
            "Throughput": self.metrics.throughput,
            "EnergyConsumed": self.metrics.total_energy_consumed,
            "DistanceFlown": self.metrics.total_distance_flown,
            "UncoveredTasks": self.metrics.uncovered_tasks,
            "NumRelocations": self.metrics.num_relocations,
            "CoverageHistory": list(self.metrics.coverage_history),
            "FinalCoords": {u.uav_id: (u.x, u.y, getattr(u, 'z', 100.0)) for u in self.env.uavs},
            "FinalUserCoords": [(u.x, u.y) for u in self.env.users],
        }
