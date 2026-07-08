"""
Phase 2 — Digital Twin Synchronization
======================================
Runs the UAV-MEC Network Simulator and syncs it with a Digital Twin.

Usage:
    python3 main.py
"""

import os
import sys
import time
import pandas as pd
from typing import List

# ── Ensure Phase 1 and Phase 2 are on sys.path ────
_PHASE2_ROOT = os.path.dirname(os.path.abspath(__file__))
_PHASE1_ROOT = os.path.abspath(os.path.join(_PHASE2_ROOT, '..', 'phase1_Physical UAV-MEC Simulator'))

if _PHASE1_ROOT not in sys.path:
    sys.path.insert(0, _PHASE1_ROOT)
if _PHASE2_ROOT not in sys.path:
    sys.path.insert(0, _PHASE2_ROOT)

import config  # type: ignore[import]
from config import USER_COUNTS, RANDOM_SEED  # type: ignore[import]
from simulator.environment import SimulationEnvironment  # type: ignore[import]
from metrics.metrics import MetricsCollector, MetricsResult  # type: ignore[import]
from digital_twin.state_repository import StateRepository  # type: ignore[import]
from digital_twin.synchronizer import DigitalTwinSynchronizer  # type: ignore[import]
from digital_twin.twin_metrics import TwinMetrics  # type: ignore[import]
from digital_twin.twin_dashboard import generate_twin_dashboard, generate_phase2_overall_plots  # type: ignore[import]

# ─── Output Directory ────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(_PHASE2_ROOT, 'results')


class TwinSimulationEnvironment(SimulationEnvironment):
    """
    Extends Phase 1 SimulationEnvironment to include Digital Twin synchronization.
    """
    def __init__(self, num_users: int, seed: int = RANDOM_SEED):
        super().__init__(num_users, seed)
        self.state_repository = StateRepository()
        self.synchronizer = DigitalTwinSynchronizer(self.state_repository)
        self.twin_metrics = TwinMetrics()
        
        # Real-state history for dashboard
        self.real_cpu_history: List[dict] = []
        self.real_throughput_history: List[float] = []
        self.real_delay_history: List[float] = []

    def run(self):
        """Override run to inject twin synchronization while preserving all new Phase 1 dynamics."""
        import math
        from simulator.environment import SimulationMode
        print(f"\n{'='*60}")
        print(f"  Running Twin Simulation: {self.num_users} users")
        print(f"{'='*60}")

        self.create_users()
        self.create_uavs()

        from simulator.association import associate_users_to_uavs  # type: ignore[import]
        associate_users_to_uavs(self.users, self.uavs)

        self.all_tasks = []
        self.dropped_tasks = []
        self.task_counter = 0
        self.queue_history = []
        self.cpu_history = []

        from simulator.communication import compute_communication_delay  # type: ignore[import]

        for t in range(config.SIMULATION_TIME):
            slot_tasks = []

            # Evolve environment hotspots
            self.update_hotspots(t)

            # NHPP load calculation from Phase 1
            daily_trend = (config.TASK_ARRIVAL_RATE * 0.5) * math.sin(2 * math.pi * t / 240.0)
            mode_modifier = 0.0
            if self.mode == SimulationMode.PEAK:
                mode_modifier = config.TASK_ARRIVAL_RATE * 1.5
            elif self.mode == SimulationMode.DISASTER:
                mode_modifier = config.TASK_ARRIVAL_RATE * 4.0
            elif self.mode == SimulationMode.SPORTS_EVENT and 480 < (t % 1000) < 520:
                mode_modifier = config.TASK_ARRIVAL_RATE * 3.0

            base_lambda = config.TASK_ARRIVAL_RATE + daily_trend + mode_modifier
            self.current_event_id = 0
            if 480 < (t % 1000) < 520:
                base_lambda += config.TASK_ARRIVAL_RATE * 1.5
                self.current_event_id = 1

            base_lambda += self.rng.normal(0, config.TASK_ARRIVAL_RATE * 0.2)
            base_lambda = max(0.01, base_lambda)

            # Generate tasks
            for user in self.users:
                user.move(config.AREA_X, config.AREA_Y, self.hotspots)
                user.task_arrival_rate = max(0.01, base_lambda * self.rng.uniform(0.8, 1.2))

                n_tasks = self.rng.poisson(user.task_arrival_rate)
                
                distances = [(u.uav_id, math.sqrt((user.x - u.x)**2 + (user.y - u.y)**2)) for u in self.uavs]
                nearest = min(distances, key=lambda x: x[1])[0]
                user.associated_uav = nearest
                
                uav = self.uavs[user.associated_uav]

                for _ in range(n_tasks):
                    task = self.generate_task(user, t)
                    task.assigned_uav = uav.uav_id
                    task.communication_delay = compute_communication_delay(user, uav, task)
                    uav.add_task(task)
                    slot_tasks.append(task)
                    user.record_request({
                        "time_slot": t,
                        "service": task.service_type,
                        "task_id": task.task_id,
                    })

            # Process communications
            slot_queue_total = 0
            slot_cpu_total = 0.0
            for uav in self.uavs:
                uav.current_interference = 0.0
                uav.current_sinr = 20.0
                _, dropped_comm = uav.process_communications(t)
                self.dropped_tasks.extend(dropped_comm)

            # Process queues
            for uav in self.uavs:
                processed, dropped_comp = uav.process_tasks(t)
                self.all_tasks.extend(processed)
                self.dropped_tasks.extend(dropped_comp)
                
                slot_queue_total += len(uav.task_queue) + len(uav.comm_queue)
                slot_cpu_total += min(uav.slot_cpu_time / config.TIME_SLOT_DURATION, 1.0)
                
            self.queue_history.append(slot_queue_total)
            self.cpu_history.append(slot_cpu_total / len(self.uavs) * 100)

            # Record real state BEFORE twin sync
            elapsed_time = (t + 1) * config.TIME_SLOT_DURATION
            real_cpu = {u.uav_id: min(u.total_cpu_time / elapsed_time, 1.0) if elapsed_time > 0 else 0.0 for u in self.uavs}
            self.real_cpu_history.append(real_cpu)

            total_successful = sum(1 for tk in self.all_tasks if tk.success)
            self.real_throughput_history.append(total_successful / elapsed_time if elapsed_time > 0 else 0.0)

            real_avg_delay = sum(tk.total_delay for tk in slot_tasks) / len(slot_tasks) if slot_tasks else 0.0
            self.real_delay_history.append(real_avg_delay)

            # Sync Twin
            twin_state = self.synchronizer.synchronize(
                time_slot=t,
                users=self.users,
                uavs=self.uavs,
                slot_tasks=slot_tasks,
                all_tasks_so_far=self.all_tasks,
                time_slot_duration=config.TIME_SLOT_DURATION,
                hotspots=self.hotspots,
            )

            # Metrics
            self.twin_metrics.compute_sync_error(
                real_uavs=self.uavs,
                twin_state=twin_state,
                elapsed_time=elapsed_time,
            )

            if (t + 1) % 10 == 0:
                print(f"  Time slot {t+1}/{config.SIMULATION_TIME} — {len(self.all_tasks)} processed, {len(self.dropped_tasks)} dropped")

        self.all_tasks.extend(self.dropped_tasks)
        self._print_sample_logs()
        self._print_twin_summary()
        return self.all_tasks

    def _print_twin_summary(self):
        print(self.twin_metrics.summary(self.synchronizer.sync_latencies))
        print(f"  Twin states stored: {self.state_repository.get_size()}")
        latest = self.state_repository.get_latest_state()
        if latest:
            elapsed = config.SIMULATION_TIME * config.TIME_SLOT_DURATION
            passed, messages = self.twin_metrics.validate(self.uavs, latest, elapsed)
            for msg in messages:
                print(f"  {msg}")


def run_all_simulations():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = []
    
    start_time = time.time()
    for i, num_users in enumerate(USER_COUNTS):
        seed = RANDOM_SEED + i
        env = TwinSimulationEnvironment(num_users=num_users, seed=seed)
        tasks = env.run()

        total_time = env.get_total_simulation_time()
        metrics = MetricsCollector.compute(
            tasks=tasks,
            uav_loads=env.get_uav_loads(),
            uav_cpu_utils=env.get_uav_cpu_utilizations(),
            num_users=num_users,
            total_time=total_time,
            queue_history=env.queue_history,
            cpu_history=env.cpu_history,
        )
        print(metrics.summary())
        all_results.append(metrics)

        # Export Twin Data
        csv_path = os.path.join(RESULTS_DIR, f'twin_state_history_{num_users}users.csv')
        env.state_repository.export_csv(csv_path)
        json_path = os.path.join(RESULTS_DIR, f'twin_state_history_{num_users}users.json')
        env.state_repository.export_json(json_path)

        twin_plot_dir = os.path.join(RESULTS_DIR, f'twin_dashboard_{num_users}users')
        generate_twin_dashboard(
            repository=env.state_repository,
            metrics=env.twin_metrics,
            real_cpu_history=env.real_cpu_history,
            real_throughput_history=env.real_throughput_history,
            real_delay_history=env.real_delay_history,
            sync_latencies=env.synchronizer.sync_latencies,
            output_dir=twin_plot_dir,
        )

    elapsed = time.time() - start_time
    
    results_csv_path = os.path.join(RESULTS_DIR, 'simulation_results.csv')
    results_df = pd.DataFrame([r.to_csv_row() for r in all_results])
    results_df.to_csv(results_csv_path, index=False)
    generate_phase2_overall_plots(all_results, RESULTS_DIR)

    print(f"\n  PHASE 2 COMPLETE in {elapsed:.2f}s")
    return all_results

if __name__ == '__main__':
    run_all_simulations()
