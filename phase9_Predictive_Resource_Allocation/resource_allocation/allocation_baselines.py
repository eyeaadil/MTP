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
    def get_std3_action(state: np.ndarray, model: torch.nn.Module) -> np.ndarray:
        """Uses the trained STD3 model to get allocation."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action = model(state_tensor).squeeze(0).numpy()
            
        return action
