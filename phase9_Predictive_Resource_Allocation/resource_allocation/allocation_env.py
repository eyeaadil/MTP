import numpy as np
from typing import Tuple, Dict

class AllocationEnv:
    """
    Simulates continuous CPU resource allocation for K tasks.
    STD3 Agent provides a continuous action vector (Softmax output).
    """
    def __init__(self, k_max: int = 8):
        self.k_max = k_max # Max tasks selected by MDDQN
        
        # State Dimension:
        # Tasks: K * 3 (rem_workload, rem_deadline, queue_pos) = 24
        # UAV: 4 (cpu_cap, cpu_usage, queue, energy) = 4
        # Future: 4 (demand, cpu_usage, queue, load) = 4
        # Scenarios: 3 (load, queue, congestion) = 3
        # Total = 35
        self.state_dim = (self.k_max * 3) + 4 + 4 + 3
        self.action_dim = self.k_max
        
        # CPU Capacity in GHz (Base Paper used 20 GHz)
        self.cpu_capacity = 20.0 
        
        self.reset()
        
    def reset(self) -> np.ndarray:
        self.current_time_slot = 0
        self.max_time_slots = 50
        
        # Internal Task States
        # For each task: [is_active(0/1), rem_workload, rem_deadline, queue_pos, initial_workload]
        self.task_states = np.zeros((self.k_max, 5))
        
        # System tracking
        self.uav_cpu_usage = 0.0
        self.uav_queue = 0.0
        self.uav_energy = 0.0
        
        # Metrics
        self.total_success = 0
        self.total_failed = 0
        self.total_delay = 0.0
        self.throughput_ghz = 0.0
        
        self._generate_tasks()
        return self._get_state()
        
    def _generate_tasks(self):
        """Randomly generates active tasks to simulate output from MDDQN."""
        rate = 0.8 if self.current_time_slot > 20 else 0.4 # Simulate a hotspot forming
        
        for i in range(self.k_max):
            if self.task_states[i, 0] == 0:
                if np.random.rand() < rate:
                    self.task_states[i, 0] = 1.0
                    self.task_states[i, 1] = np.random.uniform(5.0, 15.0) # rem_workload (GHz equivalent)
                    self.task_states[i, 2] = np.random.uniform(2.0, 6.0) # rem_deadline
                    self.task_states[i, 3] = i # queue_pos
                    self.task_states[i, 4] = self.task_states[i, 1] # initial workload
                    
    def _get_state(self) -> np.ndarray:
        state = np.zeros(self.state_dim)
        
        # 1. Task Features (24 dims)
        for i in range(self.k_max):
            if self.task_states[i, 0] == 1:
                state[i*3] = self.task_states[i, 1]     # rem_workload
                state[i*3 + 1] = self.task_states[i, 2] # rem_deadline
                state[i*3 + 2] = self.task_states[i, 3] # queue_pos
                
        # 2. UAV Features (4 dims)
        idx = self.k_max * 3
        state[idx] = self.cpu_capacity
        state[idx+1] = self.uav_cpu_usage
        state[idx+2] = self.uav_queue
        state[idx+3] = self.uav_energy
        
        # 3. Future Predicts (4 dims)
        idx += 4
        spike = 1.0 if self.current_time_slot > 15 else 0.2
        state[idx] = 10.0 * spike # future demand
        state[idx+1] = 0.9 * spike # future cpu usage
        state[idx+2] = 15.0 * spike # future queue
        state[idx+3] = 0.85 * spike # future load
        
        # 4. Scenario Features (3 dims)
        idx += 4
        state[idx] = 0.8 * spike # expected load
        state[idx+1] = 12.0 * spike # expected queue
        state[idx+2] = 0.9 * spike # expected congestion
        
        return state
        
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Action is a continuous vector sum to 1.0 (from Softmax).
        Represents fraction of CPU allocated to each task.
        """
        reward = 0.0
        
        active_tasks = np.where(self.task_states[:, 0] == 1)[0]
        
        # Time step delta
        dt = 1.0
        self.uav_cpu_usage = 0.0
        
        for i in range(self.k_max):
            if self.task_states[i, 0] == 1:
                # Decrement deadline
                self.task_states[i, 2] -= dt
                
                # Allocation fraction
                beta = action[i]
                
                # Computation completed this slot = CPU_Capacity * beta * dt
                comp_completed = self.cpu_capacity * beta * dt
                self.task_states[i, 1] -= comp_completed
                self.uav_cpu_usage += beta
                
                # Check Completion
                if self.task_states[i, 1] <= 0:
                    # R1: Completion Reward
                    reward += 10.0
                    
                    # R2: Urgency Reward (Required vs Allocated)
                    # More urgent tasks should have received higher beta
                    # Required CPU per sec = Initial Workload / Initial Deadline
                    req_cpu = self.task_states[i, 4] / (self.task_states[i, 4] / 2.0) # rough estimate
                    urgency_bonus = (beta * self.cpu_capacity) / max(0.1, req_cpu)
                    reward += urgency_bonus
                    
                    self.total_success += 1
                    self.throughput_ghz += self.task_states[i, 4]
                    
                    # Calculate delay (Assume linear burn down)
                    delay = self.task_states[i, 4] / max(1.0, (beta * self.cpu_capacity))
                    self.total_delay += delay
                    
                    self.task_states[i, 0] = 0 # Mark done
                
                # Check Failure
                elif self.task_states[i, 2] <= 0:
                    # R3: Failure Penalty
                    reward -= 20.0
                    self.total_failed += 1
                    self.task_states[i, 0] = 0 # Drop task
                    
        # Future-Aware Reward
        # If there's an expected spike coming, but we didn't process fast enough
        # We penalize if active tasks are left
        if self.current_time_slot > 15 and self.current_time_slot <= 20:
            remaining_active = np.sum(self.task_states[:, 0])
            if remaining_active == 0:
                reward += 5.0 # Reduced future overload
            else:
                reward -= 5.0 # Created future bottleneck
                
        # Update system stats
        self.uav_queue = np.sum(self.task_states[:, 0])
        # Energy = P * t, P roughly prop to cpu_usage^3
        self.uav_energy += (self.uav_cpu_usage ** 3) * 1.0 
        
        self.current_time_slot += 1
        self._generate_tasks()
        
        done = self.current_time_slot >= self.max_time_slots
        next_state = self._get_state()
        
        info = {
            "success": self.total_success,
            "failed": self.total_failed,
            "throughput": self.throughput_ghz,
            "avg_delay": self.total_delay / max(1, self.total_success),
            "cpu_utilization": self.uav_cpu_usage,
            "queue": self.uav_queue
        }
        
        return next_state, reward, done, info
