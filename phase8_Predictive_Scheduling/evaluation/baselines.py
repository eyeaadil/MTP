import numpy as np
from typing import List, Tuple
from environment.scheduling_env import SchedulingEnv

class Baselines:
    @staticmethod
    def get_fcfs_action(env: SchedulingEnv, mask: np.ndarray) -> np.ndarray:
        """First Come First Serve: We mock it by picking users with lowest remaining deadline (most urgent)."""
        action = np.zeros(env.num_users)
        valid_indices = np.where(mask == 1)[0]
        
        if len(valid_indices) == 0:
            return action
            
        # Get deadlines for valid users
        deadlines = [env.user_states[i, 3] for i in valid_indices]
        
        # Sort by deadline ascending (most urgent first)
        sorted_valid = [x for _, x in sorted(zip(deadlines, valid_indices))]
        
        selected = sorted_valid[:env.o_max]
        action[selected] = 1.0
        return action

    @staticmethod
    def get_random_action(env: SchedulingEnv, mask: np.ndarray) -> np.ndarray:
        """Random Scheduling"""
        action = np.zeros(env.num_users)
        valid_indices = np.where(mask == 1)[0]
        
        if len(valid_indices) == 0:
            return action
            
        num_to_select = min(env.o_max, len(valid_indices))
        selected = np.random.choice(valid_indices, num_to_select, replace=False)
        action[selected] = 1.0
        return action
        
    @staticmethod
    def get_round_robin_action(env: SchedulingEnv, mask: np.ndarray, current_rr_index: int) -> Tuple[np.ndarray, int]:
        """Round Robin Scheduling"""
        action = np.zeros(env.num_users)
        valid_indices = np.where(mask == 1)[0]
        
        if len(valid_indices) == 0:
            return action, current_rr_index
            
        selected = []
        start_idx = current_rr_index
        count = 0
        
        # Scan through all users to find up to o_max valid ones starting from RR index
        for i in range(env.num_users):
            idx = (start_idx + i) % env.num_users
            if mask[idx] == 1:
                selected.append(idx)
                if len(selected) >= env.o_max:
                    current_rr_index = (idx + 1) % env.num_users
                    break
                    
        action[selected] = 1.0
        return action, current_rr_index
