import numpy as np
from typing import List, Tuple, Dict, Any

class SchedulingEnv:
    """
    Simulates the UAV-MEC transmission scheduling environment.
    Provides the state, processes the MDDQN multi-discrete action,
    and returns the next state and reward.
    """
    
    def __init__(self, num_users: int = 50, o_max: int = 8):
        self.num_users = num_users
        self.o_max = o_max # OFDMA limit (max users transmitting simultaneously)
        
        # State Dimension:
        # Users: N * 3 (task_size, rem_data, rem_deadline) = 150
        # UAV: 4 (load, queue, cache, bw) = 4
        # Future: 3 (demand, load, congestion) = 3
        # Scenarios: 4 (probs) = 4
        # Total = 161
        self.state_dim = (self.num_users * 3) + 4 + 3 + 4
        self.action_dim = self.num_users
        
        self.reset()
        
    def reset(self) -> np.ndarray:
        """Resets the environment for a new episode."""
        self.current_time_slot = 0
        self.max_time_slots = 50
        
        # Internal User States
        # For each user: [has_task(0/1), task_size, rem_data, deadline]
        self.user_states = np.zeros((self.num_users, 4))
        
        # Internal UAV State
        self.uav_queue = 0.0
        self.uav_load = 0.0
        
        # Metrics
        self.total_success = 0
        self.total_failed = 0
        self.total_delay = 0.0
        self.transmitted_bits = 0.0
        
        return self._get_state()
        
    def _get_state(self) -> np.ndarray:
        """Builds the 161-dimensional state vector."""
        state = np.zeros(self.state_dim)
        
        # 1. User features (150 dims)
        for i in range(self.num_users):
            if self.user_states[i, 0] == 1: # has task
                state[i*3] = self.user_states[i, 1]     # task size
                state[i*3 + 1] = self.user_states[i, 2] # remaining data
                state[i*3 + 2] = self.user_states[i, 3] # remaining deadline
            else:
                # Masked out basically
                state[i*3:i*3+3] = 0.0
                
        # 2. UAV features (4 dims)
        idx = self.num_users * 3
        state[idx] = self.uav_load
        state[idx+1] = self.uav_queue
        state[idx+2] = 0.8 # cache usage mockup
        state[idx+3] = 0.6 # bandwidth usage mockup
        
        # 3. Future Predicts (3 dims)
        idx += 4
        # Mocking Informer predictions based on time slot
        traffic_spike = 1.0 if self.current_time_slot > 20 else 0.2
        state[idx] = 100 * traffic_spike  # future demand
        state[idx+1] = 0.9 * traffic_spike # future load
        state[idx+2] = 0.85 * traffic_spike # future congestion
        
        # 4. Scenarios (4 dims)
        idx += 3
        state[idx] = 0.1 # Normal
        state[idx+1] = 0.2 # High Traffic
        state[idx+2] = 0.6 # Hotspot (high probability)
        state[idx+3] = 0.1 # Congestion
        
        return state
        
    def get_action_mask(self) -> np.ndarray:
        """Returns a binary mask (1 for valid, 0 for invalid). Users without tasks are invalid."""
        mask = np.zeros(self.num_users)
        for i in range(self.num_users):
            if self.user_states[i, 0] == 1:
                mask[i] = 1.0
        return mask
        
    def _generate_traffic(self):
        """Generates random Poisson traffic for users."""
        rate = 0.5 if self.current_time_slot <= 20 else 2.5 # Hotspot later
        for i in range(self.num_users):
            if self.user_states[i, 0] == 0: # If idle
                if np.random.rand() < (rate / 10.0): # scaled prob
                    self.user_states[i, 0] = 1
                    self.user_states[i, 1] = np.random.uniform(1.0, 5.0) # task size (MB)
                    self.user_states[i, 2] = self.user_states[i, 1] # rem data
                    self.user_states[i, 3] = np.random.randint(5, 15) # deadline slots
                    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Takes an action (binary vector of size N)
        Returns next_state, reward, done, info
        """
        # 1. Enforce OFDMA constraint
        selected_users = np.where(action == 1)[0]
        if len(selected_users) > self.o_max:
            # If network chose too many, take top Omax (in practice RL handles this via penalties, but we hard limit)
            selected_users = selected_users[:self.o_max]
            
        reward = 0.0
        
        # 2. Process Transmission
        for u_idx in range(self.num_users):
            if self.user_states[u_idx, 0] == 1: # Has task
                # Decrement deadline
                self.user_states[u_idx, 3] -= 1
                
                # If selected, transmit data
                if u_idx in selected_users:
                    # Shannon capacity mockup
                    transmit_rate = 1.5 # MB/s
                    self.user_states[u_idx, 2] -= transmit_rate
                    
                    # Check Completion
                    if self.user_states[u_idx, 2] <= 0:
                        # R1: Success Reward
                        reward += 10.0 
                        
                        # R2: Urgency Reward (Original Deadline / Remaining Time)
                        # The closer to deadline it finishes, the higher the urgency value.
                        rem_time = max(1.0, self.user_states[u_idx, 3])
                        urgency = self.user_states[u_idx, 1] / rem_time
                        reward += urgency
                        
                        self.total_success += 1
                        self.transmitted_bits += self.user_states[u_idx, 1]
                        self.total_delay += (self.user_states[u_idx, 1] / transmit_rate) # Mock delay
                        
                        # Reset user
                        self.user_states[u_idx, 0] = 0
                
                # Check Failure (Deadline missed)
                if self.user_states[u_idx, 0] == 1 and self.user_states[u_idx, 3] <= 0:
                    # R3: Failure Penalty
                    reward -= 20.0
                    self.total_failed += 1
                    self.user_states[u_idx, 0] = 0 # Drop task
                    
        # 3. Process UAV Execution (FCFS Queue Mockup)
        # Assuming transmitted tasks enter queue and are processed
        tasks_arrived = len([u for u in selected_users if self.user_states[u, 0] == 0]) # finished this slot
        self.uav_queue += tasks_arrived
        processed = min(self.uav_queue, 3.0) # Process 3 tasks per slot
        self.uav_queue -= processed
        self.uav_load = min(1.0, self.uav_queue / 20.0)
        
        # 4. Novel Future-Aware Reward
        # If the future predicts a traffic spike, scheduling now clears the queue
        if self.current_time_slot > 15 and self.current_time_slot <= 20: # Preparing for spike
            if len(selected_users) > 0:
                reward += 5.0 # Preparing for future demand
                
        if self.uav_load < 0.5 and len(selected_users) > 0:
            reward += 10.0 # Congestion avoidance (keeping load low)
            
        # 5. Advance time
        self.current_time_slot += 1
        self._generate_traffic()
        
        done = self.current_time_slot >= self.max_time_slots
        next_state = self._get_state()
        
        info = {
            "success": self.total_success,
            "failed": self.total_failed,
            "throughput": self.transmitted_bits,
            "avg_delay": self.total_delay / max(1, self.total_success),
            "queue": self.uav_queue,
            "load": self.uav_load
        }
        
        return next_state, reward, done, info
