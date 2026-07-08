"""
Simulation Environment
======================
Main simulation engine that orchestrates the full MEC simulation loop.

Flow:
    1. Create users (random positions)
    2. Create UAVs (fixed positions)
    3. Associate each user to nearest UAV
    4. For each time slot:
       a. Generate tasks per user (Poisson)
       b. Compute communication delay for each task
       c. Add tasks to UAV queues
       d. Process all UAV queues
    5. Collect all task results
"""

import math
import numpy as np
import enum
from typing import List, Tuple, Dict

import config
from config import (
    AREA_X, AREA_Y,
    NUM_UAVS, UAV_POSITIONS,
    TASK_ARRIVAL_RATE,
    TASK_SIZE_MIN, TASK_SIZE_MAX,
    TASK_DEADLINE_MIN, TASK_DEADLINE_MAX,
    RANDOM_SEED,
    UAV_CPU_CAPACITIES_GHZ,
)
from models.user import User
from models.uav import UAV
from models.task import Task
from models.service import SERVICE_CATALOG, SERVICE_NAMES
from simulator.association import associate_users_to_uavs
from simulator.communication import compute_communication_delay, compute_distance_3d, compute_channel_gain
from config import TRANSMIT_POWER

class SimulationMode(enum.Enum):
    NORMAL = "NORMAL"
    PEAK = "PEAK"
    DISASTER = "DISASTER"
    SPORTS_EVENT = "SPORTS_EVENT"
    AIRPORT = "AIRPORT"
    OFFICE_HOURS = "OFFICE_HOURS"


class SimulationEnvironment:
    """
    Main simulation engine for the UAV-MEC network.

    Runs the full simulation for a given number of users and returns
    all completed tasks with their computed delays and success status.
    """

    def __init__(self, num_users: int, seed: int = RANDOM_SEED):
        self.num_users = num_users
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        self.users: List[User] = []
        self.uavs: List[UAV] = []
        self.task_counter = 0
        self.hotspots: List[dict] = []
        self.current_event_id: int = 0
        self.mode = SimulationMode.NORMAL
        self.queue_history = []
        self.cpu_history = []
        self.dropped_tasks = []

    # ── Setup ────────────────────────────────────────────────────────────

    def create_users(self) -> None:
        """Create users at random positions within the simulation area."""
        self.users = []
        for i in range(self.num_users):
            user = User(
                user_id=i,
                x=self.rng.uniform(0, AREA_X),
                y=self.rng.uniform(0, AREA_Y),
                task_arrival_rate=TASK_ARRIVAL_RATE,
            )
            self.users.append(user)

    def create_uavs(self) -> None:
        """Create UAVs at predefined positions with heterogeneous CPUs."""
        self.uavs = []
        for i in range(NUM_UAVS):
            x, y, z = UAV_POSITIONS[i]
            uav = UAV(uav_id=i, x=x, y=y, z=z)
            if i < len(UAV_CPU_CAPACITIES_GHZ):
                uav.cpu_capacity = UAV_CPU_CAPACITIES_GHZ[i] * 1e9
            self.uavs.append(uav)

    # ── Task Generation ──────────────────────────────────────────────────

    def generate_task(self, user: User, time_slot: int) -> Task:
        """
        Generate a single task for a user.

        - Service type: random from the catalog
        - Task size: uniform in [TASK_SIZE_MIN, TASK_SIZE_MAX] bits
        - CPU cycles: from the selected service's cpu_requirement
        - Deadline: uniform in [TASK_DEADLINE_MIN, TASK_DEADLINE_MAX] seconds
        """
        # Random service selection (Zipf distribution for realistic caching evaluation)
        # alpha = 1.2 is typical for edge caching (higher alpha = more skewed)
        alpha = 1.2
        num_services = len(SERVICE_NAMES)
        if not hasattr(self, 'zipf_probs'):
            ranks = np.arange(1, num_services + 1)
            weights = 1.0 / (ranks ** alpha)
            self.zipf_probs = weights / weights.sum()
            
        service_name = self.rng.choice(SERVICE_NAMES, p=self.zipf_probs)
        service = SERVICE_CATALOG[service_name]

        task = Task(
            task_id=self.task_counter,
            user_id=user.user_id,
            service_type=service_name,
            task_size=self.rng.uniform(TASK_SIZE_MIN, TASK_SIZE_MAX),
            cpu_cycles=service.cpu_requirement,
            deadline=self.rng.uniform(TASK_DEADLINE_MIN, TASK_DEADLINE_MAX),
            generation_time=time_slot,
        )
        self.task_counter += 1
        return task

    # ── Dynamics ────────────────────────────────────────────────────────
    
    def update_hotspots(self, time_slot: int) -> None:
        """Evolve multiple hotspots over time (appear, move, disappear)."""
        # Decrease lifetime and remove dead ones
        for hs in self.hotspots:
            hs['lifetime'] -= 1
        self.hotspots = [hs for hs in self.hotspots if hs['lifetime'] > 0]
            
        # Randomly add new hotspots (up to 5 simultaneously)
        categories = ['MALL', 'OFFICE', 'AIRPORT', 'CONCERT', 'FESTIVAL', 'UNIVERSITY']
        if len(self.hotspots) < 5 and self.rng.random() < 0.1:
            self.hotspots.append({
                'id': self.rng.randint(1000, 9999),
                'category': self.rng.choice(categories),
                'x': self.rng.uniform(0, AREA_X),
                'y': self.rng.uniform(0, AREA_Y),
                'radius': self.rng.uniform(300, 1500),
                'intensity': self.rng.uniform(0.5, 2.0),
                'lifetime': self.rng.randint(50, 300)
            })
            
        # Move slightly
        for hs in self.hotspots:
            hs['x'] = max(0, min(AREA_X, hs['x'] + self.rng.uniform(-10, 10)))
            hs['y'] = max(0, min(AREA_Y, hs['y'] + self.rng.uniform(-10, 10)))

    # ── Main Simulation Loop ─────────────────────────────────────────────

    def run(self) -> List[Task]:
        """
        Run the full simulation.

        Returns:
            List of all tasks with computed delays and success status.
        """
        print(f"\n{'='*60}")
        print(f"  Running simulation: {self.num_users} users, {NUM_UAVS} UAVs")
        print(f"  Area: {AREA_X}m × {AREA_Y}m | Time slots: {config.SIMULATION_TIME}")
        print(f"{'='*60}")

        # 1. Setup
        self.create_users()
        self.create_uavs()

        # 2. Associate users to UAVs (nearest UAV)
        associate_users_to_uavs(self.users, self.uavs)

        self.all_tasks = []
        self.dropped_tasks = []
        self.task_counter = 0
        self.queue_history = []
        self.cpu_history = []
        self.current_time_slot = 0
        
        # 3. Simulation loop
        for t in range(config.SIMULATION_TIME):
            state = self.step()
            
            # Record metrics
            self.queue_history.append(state["total_queue"])
            self.cpu_history.append(state["avg_cpu_utilization"])
            
            # Progress indicator every 10 slots
            if (t + 1) % 10 == 0:
                print(f"  Time slot {t+1}/{config.SIMULATION_TIME} — "
                      f"{len(self.all_tasks)} processed, {len(self.dropped_tasks)} dropped, queue={state['total_queue']}")

        # Combine all tasks for final metrics (so failures are included in success rate)
        self.all_tasks.extend(self.dropped_tasks)

        # 4. Print sample task logs
        self._print_sample_logs()

        return self.all_tasks

    def step(self, action=None) -> dict:
        """
        Execute one time slot of the simulation.
        
        Args:
            action: Optional RL action (e.g., scheduling masks, CPU fractions)
            
        Returns:
            dict: Observation state of the environment
        """
        t = getattr(self, 'current_time_slot', 0)
        
        # --- NEW: RECURRING FLASH CROWD EVENT LOGIC ---
        # Keep 80% of users swarming UAV 0 for 40 slots out of every 100 slots (e.g. 30-70, 130-170, 230-270)
        cycle_slot = self.current_time_slot % 100
        
        if 30 <= cycle_slot < 70:
            target_uav = self.uavs[0] # Target UAV 0
            for user in self.users[:int(len(self.users) * 0.8)]:
                # Continually force their target to stay near UAV 0
                user.target_x = target_uav.x + np.random.uniform(-50, 50)
                user.target_y = target_uav.y + np.random.uniform(-50, 50)
                user.speed = user.max_speed # Keep running if pushed away
                user.traffic_state = 'Streaming' # Keep spamming tasks
                
        # At slot 70 of the cycle, the event ends. Send them away.
        elif cycle_slot == 70:
            for user in self.users:
                user.target_x = np.random.uniform(0, config.AREA_X)
                user.target_y = np.random.uniform(0, config.AREA_Y)
                user.traffic_state = 'Idle' # Stop spamming
        # ------------------------------------
        
        slot_tasks = []
        
        # Evolve environment
        self.update_hotspots(t)
        
        # Non-Homogeneous Poisson Process (NHPP) for dynamic arrival rate lambda(t)
        # lambda(t) = base + daily_trend + mode_specific_events + noise
        daily_trend = (TASK_ARRIVAL_RATE * 0.5) * math.sin(2 * math.pi * t / 240.0)
        
        mode_modifier = 0.0
        if self.mode == SimulationMode.PEAK:
            mode_modifier = TASK_ARRIVAL_RATE * 1.5
        elif self.mode == SimulationMode.DISASTER:
            mode_modifier = TASK_ARRIVAL_RATE * 4.0
        elif self.mode == SimulationMode.SPORTS_EVENT and 480 < (t % 1000) < 520:
            mode_modifier = TASK_ARRIVAL_RATE * 3.0
            
        base_lambda = TASK_ARRIVAL_RATE + daily_trend + mode_modifier
        
        # Event spikes (Event ID)
        self.current_event_id = 0
        if 480 < (t % 1000) < 520:
            base_lambda += TASK_ARRIVAL_RATE * 1.5
            self.current_event_id = 1
            
        # Random noise for stochastic NHPP realization
        base_lambda += self.rng.normal(0, TASK_ARRIVAL_RATE * 0.2)
        base_lambda = max(0.01, base_lambda)

        # Pass 1: Generate tasks and map transmitting users
        temp_slot_tasks = []
        transmitting_users = {}

        for user in self.users:
            # User mobility biased by multiple hotspots
            user.move(AREA_X, AREA_Y, self.hotspots)
            user._update_traffic_state()
            user.task_arrival_rate = max(0.01, base_lambda * self.rng.uniform(0.8, 1.2))
            
            n_tasks = self.rng.poisson(user.dynamic_task_arrival_rate)
            
            # Re-associate user to nearest UAV due to movement
            # Simple nearest calculation
            distances = [(u.uav_id, math.sqrt((user.x - u.x)**2 + (user.y - u.y)**2)) for u in self.uavs]
            nearest = min(distances, key=lambda x: x[1])[0]
            user.associated_uav = nearest
            
            if n_tasks > 0:
                transmitting_users[user.user_id] = user
                uav = self.uavs[user.associated_uav]

                for _ in range(n_tasks):
                    task = self.generate_task(user, t)
                    task.assigned_uav = uav.uav_id
                    temp_slot_tasks.append((user, uav, task))

        # Pass 2: Calculate CCI and enqueue tasks
        for user, uav, task in temp_slot_tasks:
            interference = 0.0
            for other_user_id, other_user in transmitting_users.items():
                if other_user.user_id != user.user_id:
                    dist = compute_distance_3d(other_user, uav)
                    gain = compute_channel_gain(dist)
                    # I = P_tx * g
                    interference += TRANSMIT_POWER * gain

            # Compute communication delay with interference
            comm_delay = compute_communication_delay(user, uav, task, interference=interference)
            task.communication_delay = comm_delay

            # Add to UAV queue
            uav.add_task(task)
            slot_tasks.append(task)

            # Record in user history
            user.record_request({
                "time_slot": t,
                "service": task.service_type,
                "task_id": task.task_id,
            })

        # First process communications for all UAVs to move tasks to task_queue
        slot_queue_total = 0
        slot_cpu_total = 0.0
        
        for uav in self.uavs:
            # Update SINR/Interference before communication (simple approximation)
            uav.current_interference = 0.0 # Phase 7 can expand on precise interference mapping
            uav.current_sinr = 20.0 # 20 dB default, would drop if interference rises
            _, dropped_comm = uav.process_communications(t)
            self.dropped_tasks.extend(dropped_comm)
        
        # Process all UAV compute queues
        for uav in self.uavs:
            processed, dropped_comp = uav.process_tasks(t)
            self.all_tasks.extend(processed)
            self.dropped_tasks.extend(dropped_comp)
            
            slot_queue_total += len(uav.task_queue) + len(uav.comm_queue)
            # Compute slot CPU util fraction for this UAV (max 1.0)
            slot_cpu_total += min(uav.slot_cpu_time / config.TIME_SLOT_DURATION, 1.0)
            
        self.current_time_slot = t + 1
        
        # Compile and return observation state
        state = {
            "time_slot": t,
            "uav_states": [uav.get_twin_state() for uav in self.uavs],
            "user_states": [user.get_twin_state() for user in self.users],
            "total_queue": slot_queue_total,
            "avg_cpu_utilization": slot_cpu_total / len(self.uavs) * 100 if self.uavs else 0
        }
        return state

    def _print_sample_logs(self, n: int = 10) -> None:
        """Print sample task logs to console."""
        print(f"\n  --- Sample Task Logs (first {n}) ---")
        for task in self.all_tasks[:n]:
            status = "Success" if task.success else "Failure"
            print(
                f"  Time {task.generation_time:3d} | "
                f"User {task.user_id:4d} | "
                f"Requested {task.service_type:20s} | "
                f"Delay = {task.total_delay:.4f} sec | "
                f"{status}"
            )
        print(f"  ... ({len(self.all_tasks)} total tasks)")

    # ── Accessors ────────────────────────────────────────────────────────

    def get_uav_loads(self) -> Dict[int, int]:
        """Get the total number of tasks processed by each UAV."""
        return {uav.uav_id: uav.total_processed for uav in self.uavs}

    def get_uav_cpu_utilizations(self) -> Dict[int, float]:
        """Get CPU utilization for each UAV."""
        total_time = config.SIMULATION_TIME * config.TIME_SLOT_DURATION
        return {
            uav.uav_id: uav.get_cpu_utilization(total_time)
            for uav in self.uavs
        }

    def get_total_simulation_time(self) -> float:
        """Total simulation time in seconds."""
        return config.SIMULATION_TIME * config.TIME_SLOT_DURATION
