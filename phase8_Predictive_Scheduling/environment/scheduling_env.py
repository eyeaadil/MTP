import numpy as np
from typing import List, Tuple, Dict, Any

class SchedulingEnv:
    """
    Simulates the UAV-MEC transmission scheduling environment.
    Provides the state, processes the MDDQN multi-discrete action,
    and returns the next state and reward.
    """
    
    def __init__(self, physical_env: Any, scenarios: List[Any] = None, o_max: int = 8):
        self.env = physical_env
        self.scenarios = scenarios or []
        self.o_max = o_max # OFDMA limit (max users transmitting simultaneously)
        
        self.num_users = len(self.env.users) if self.env else 50
        self.num_uavs = len(self.env.uavs) if self.env else 5
        
        # State Dimension:
        # Users: N * 3 (task_size, rem_data, rem_deadline)
        # UAV: M * 4 (load, queue, cache, bw)
        # Future/Scenarios: 7
        self.state_dim = (self.num_users * 3) + (self.num_uavs * 4) + 7
        self.action_dim = self.num_users
        
        self.reset()
        
    def reset(self) -> np.ndarray:
        """Resets the environment for a new episode."""
        self.current_time_slot = 0
        self.max_time_slots = 50
        
        # Metrics
        self.total_success = 0
        self.total_failed = 0
        self.total_delay = 0.0
        self.transmitted_bits = 0.0
        
        return self._get_state()
        
    def _get_state(self, use_future: bool = True) -> np.ndarray:
        """Builds the dynamically sized state vector."""
        if not self.env:
            return np.zeros(self.state_dim)
            
        state_dict = {
            "users": self._extract_user_features(),
            "uavs": self._extract_uav_features()
        }
        if use_future:
            state_dict["future"] = self._extract_phase4_scenarios()
        else:
            state_dict["future"] = np.zeros(7)
            
        return np.concatenate([v.flatten() for v in state_dict.values()])

    def _extract_user_features(self) -> np.ndarray:
        features = np.zeros((self.num_users, 3))
        for i, user in enumerate(self.env.users):
            active_task = None
            for uav in self.env.uavs:
                for t in uav.comm_queue:
                    if t.user_id == user.user_id:
                        active_task = t
                        break
                if active_task: break
            
            if active_task:
                features[i, 0] = active_task.task_size
                features[i, 1] = active_task.task_size
                rem_deadline = active_task.max_delay - (self.current_time_slot - active_task.generation_time)
                features[i, 2] = max(0, rem_deadline)
        return features

    def _extract_uav_features(self) -> np.ndarray:
        features = np.zeros((self.num_uavs, 4))
        for i, uav in enumerate(self.env.uavs):
            features[i, 0] = len(uav.task_queue) / 10.0
            features[i, 1] = len(uav.comm_queue) / 10.0
            features[i, 2] = len(getattr(uav, 'cached_services', {})) / 5.0
            features[i, 3] = getattr(uav, 'current_sinr', 50.0) / 100.0
        return features

    def _extract_phase4_scenarios(self) -> np.ndarray:
        features = np.zeros(7)
        if self.scenarios:
            best_scen = max(self.scenarios, key=lambda s: s.probability)
            features[0] = len(self.env.users) * 0.5 * best_scen.probability
            features[1] = 0.8 * best_scen.probability
            features[2] = 0.7 * best_scen.probability
            
            for i, scen in enumerate(self.scenarios[:4]):
                features[3+i] = scen.probability
        return features
        
    def get_action_mask(self) -> np.ndarray:
        """Returns a binary mask (1 for valid, 0 for invalid). Users without active tasks in comm_queue are invalid."""
        mask = np.zeros(self.num_users)
        if not self.env:
            return mask
        active_user_ids = set()
        for uav in self.env.uavs:
            for t in uav.comm_queue:
                active_user_ids.add(t.user_id)
                
        for i, user in enumerate(self.env.users):
            if user.user_id in active_user_ids:
                mask[i] = 1.0
        return mask
                    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Takes an action (binary vector of size N)
        Returns next_state, reward, done, info
        """
        # 1. Enforce OFDMA constraint
        selected_users = np.where(action == 1)[0]
        if len(selected_users) > self.o_max:
            selected_users = selected_users[:self.o_max]
            
        selected_user_ids = {self.env.users[i].user_id for i in selected_users if i < len(self.env.users)}
        
        # Filter UAV comm queues
        for uav in self.env.uavs:
            original_queue = list(uav.comm_queue)
            uav.comm_queue = []
            delayed_tasks = []
            
            for task in original_queue:
                if task.user_id in selected_user_ids:
                    uav.comm_queue.append(task)
                else:
                    delayed_tasks.append(task)
            
            uav._delayed_tasks = delayed_tasks
            
        # 2. Process Transmission (Advance Simulator)
        completed = []
        dropped = []
        
        for uav in self.env.uavs:
            _, dropped_comm = uav.process_communications(self.current_time_slot)
            dropped.extend(dropped_comm)
            
        for uav in self.env.uavs:
            processed, dropped_comp = uav.process_tasks(self.current_time_slot)
            completed.extend(processed)
            dropped.extend(dropped_comp)
            
        # Restore delayed tasks
        for uav in self.env.uavs:
            if hasattr(uav, '_delayed_tasks'):
                uav.comm_queue = uav._delayed_tasks + uav.comm_queue
                del uav._delayed_tasks
                
        # 3. Physics-Based Reward Calculation
        success_reward = 10.0 * len(completed)
        failure_penalty = -20.0 * len(dropped)
        total_queue_len = sum(len(uav.comm_queue) + len(uav.task_queue) for uav in self.env.uavs)
        queue_penalty = -0.1 * total_queue_len
        
        reward = success_reward + failure_penalty + queue_penalty
        
        # 4. Advance time and metrics
        self.total_success += len(completed)
        self.total_failed += len(dropped)
        self.transmitted_bits += sum(t.task_size for t in completed)
        self.total_delay += sum(t.total_delay for t in completed)
        
        self.current_time_slot += 1
        done = self.current_time_slot >= self.max_time_slots
        
        info = {
            "success": self.total_success,
            "failed": self.total_failed,
            "throughput": self.transmitted_bits,
            "avg_delay": self.total_delay / max(1, self.total_success),
            "queue": total_queue_len,
            "load": total_queue_len / max(1.0, len(self.env.uavs) * 10.0)
        }
        
        return self._get_state(), reward, done, info
