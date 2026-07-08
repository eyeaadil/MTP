import numpy as np
from typing import Tuple, Dict, Any, List

class AllocationEnv:
    """
    Simulates continuous CPU resource allocation for K tasks.
    STD3 Agent provides a continuous action vector (Softmax output).
    """
    def __init__(self, uav_reference: Any = None, scenarios: List[Any] = None, k_max: int = 10):
        self.uav = uav_reference
        self.scenarios = scenarios or []
        self.k_max = k_max # Max tasks selected by STD3
        
        # State Dimension:
        # Tasks: K * 3 (rem_workload, rem_deadline, queue_pos)
        # UAV: 4 (cpu_cap, cpu_usage, queue, energy)
        # Future/Scenarios: 7
        self.future_dim = 7
        self.state_dim = (self.k_max * 3) + 4 + self.future_dim
        self.action_dim = self.k_max
        
        # CPU Capacity in GHz
        self.cpu_capacity = getattr(self.uav, 'cpu_capacity', 20.0) if self.uav else 20.0
        
        self.reset()
        
    def reset(self) -> np.ndarray:
        self.current_time_slot = 0
        self.max_time_slots = 50
        
        # System tracking
        self.uav_cpu_usage = 0.0
        self.uav_queue = 0.0
        self.uav_energy = 0.0
        
        # Metrics
        self.total_success = 0
        self.total_failed = 0
        self.total_delay = 0.0
        self.throughput_ghz = 0.0
        
        return self._get_state()
        
    def _get_state(self, use_future: bool = True) -> np.ndarray:
        state_dict = {
            "tasks": self._extract_task_features(),
            "uav": self._extract_uav_features(),
        }
        
        if use_future:
            state_dict["future"] = self._extract_future_features()
        else:
            state_dict["future"] = np.zeros(self.future_dim)
            
        return np.concatenate([v.flatten() for v in state_dict.values()])
        
    def _extract_task_features(self) -> np.ndarray:
        features = np.zeros((self.k_max, 3))
        if self.uav and hasattr(self.uav, 'task_queue'):
            for i, task in enumerate(self.uav.task_queue[:self.k_max]):
                features[i, 0] = task.cpu_cycles
                rem_deadline = task.max_delay - (self.current_time_slot - task.generation_time)
                features[i, 1] = max(0, rem_deadline)
                features[i, 2] = i
        return features
        
    def _extract_uav_features(self) -> np.ndarray:
        features = np.zeros(4)
        if self.uav:
            features[0] = self.cpu_capacity
            features[1] = self.uav_cpu_usage
            features[2] = len(getattr(self.uav, 'task_queue', []))
            features[3] = self.uav_energy
        return features

    def _extract_future_features(self) -> np.ndarray:
        features = np.zeros(self.future_dim)
        if self.scenarios:
            best_scen = max(self.scenarios, key=lambda s: s.probability)
            spike = best_scen.probability
            features[0] = 10.0 * spike
            features[1] = 0.9 * spike
            features[2] = 15.0 * spike
            features[3] = 0.85 * spike
            for i, scen in enumerate(self.scenarios[:3]):
                if 4+i < self.future_dim:
                    features[4+i] = scen.probability
        return features
        
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Action is a continuous vector sum to 1.0 (from Softmax).
        Represents fraction of CPU allocated to each task.
        """
        reward = 0.0
        dt = 1.0
        self.uav_cpu_usage = 0.0
        
        if not self.uav or not hasattr(self.uav, 'task_queue'):
            self.current_time_slot += 1
            return self._get_state(), 0.0, self.current_time_slot >= self.max_time_slots, {}
            
        active_tasks = self.uav.task_queue[:self.k_max]
        num_active_tasks = len(active_tasks)
        
        if num_active_tasks == 0:
            self.current_time_slot += 1
            return self._get_state(), 0.0, self.current_time_slot >= self.max_time_slots, {
                "success": self.total_success, "failed": self.total_failed, 
                "throughput": self.throughput_ghz, "avg_delay": 0.0,
                "cpu_utilization": 0.0, "queue": 0
            }
            
        # Extract fractions only for active tasks
        active_fractions = action[:num_active_tasks]
        
        # RE-NORMALIZE so active tasks get 100% of CPU
        sum_fractions = np.sum(active_fractions)
        if sum_fractions > 0:
            normalized_action = active_fractions / sum_fractions
        else:
            normalized_action = np.ones(num_active_tasks) / num_active_tasks
            
        completed_tasks = []
        dropped_tasks = []
        
        for i, task in enumerate(active_tasks):
            rem_deadline = task.max_delay - (self.current_time_slot - task.generation_time)
            
            beta = normalized_action[i]
            comp_completed = self.cpu_capacity * beta * dt
            task.cpu_cycles -= comp_completed
            self.uav_cpu_usage += beta
            
            if task.cpu_cycles <= 0:
                completed_tasks.append(task)
                self.total_success += 1
                self.throughput_ghz += getattr(task, 'initial_cpu_cycles', comp_completed)
                
                delay = getattr(task, 'initial_cpu_cycles', comp_completed) / max(0.1, (beta * self.cpu_capacity))
                self.total_delay += delay
                
            elif rem_deadline <= 0:
                dropped_tasks.append(task)
                self.total_failed += 1
                
        # Remove completed/dropped from queue
        for t in completed_tasks + dropped_tasks:
            if t in self.uav.task_queue:
                self.uav.task_queue.remove(t)
                
        # Physics-based reward
        success_reward = 10.0 * len(completed_tasks)
        failure_penalty = -20.0 * len(dropped_tasks)
        reward = success_reward + failure_penalty
        
        self.uav_queue = len(self.uav.task_queue)
        self.uav_energy += (self.uav_cpu_usage ** 3) * 1.0
        
        self.current_time_slot += 1
        done = self.current_time_slot >= self.max_time_slots
        
        info = {
            "success": self.total_success,
            "failed": self.total_failed,
            "throughput": self.throughput_ghz,
            "avg_delay": self.total_delay / max(1, self.total_success),
            "cpu_utilization": self.uav_cpu_usage,
            "queue": self.uav_queue
        }
        
        return self._get_state(), reward, done, info
