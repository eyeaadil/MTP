import numpy as np
import torch
from typing import Tuple

class AllocationBaselines:
    @staticmethod
    def get_equal_allocation(k_max: int) -> np.ndarray:
        """Equal Allocation: Every task gets 1/K of the CPU."""
        return np.ones(k_max) / k_max

    @staticmethod
    def get_random_allocation(k_max: int) -> np.ndarray:
        """Random Allocation: Random fractions that sum to 1.0."""
        action = np.random.rand(k_max)
        return action / np.sum(action)

    @staticmethod
    def get_std3_action(state: np.ndarray, model: torch.nn.Module, use_future: bool = True) -> np.ndarray:
        """Uses the trained STD3 model to get allocation."""
        if not use_future:
            state_copy = state.copy()
            # state dim = 35. 
            # 24 Task + 4 UAV + 4 Future + 3 Scenarios
            # Zero out future (idx 28:32) and scenarios (idx 32:35)
            state_copy[28:35] = 0.0
            state_tensor = torch.FloatTensor(state_copy).unsqueeze(0)
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            
        with torch.no_grad():
            action = model(state_tensor).squeeze(0).numpy()
            
        return action
