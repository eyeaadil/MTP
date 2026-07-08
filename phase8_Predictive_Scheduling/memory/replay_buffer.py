import random
import numpy as np
import torch
from collections import deque
from typing import Tuple

class ReplayBuffer:
    """
    Stores transitions (state, action, reward, next_state, done) for training.
    """
    def __init__(self, capacity: int = 100000, device: str = 'cpu'):
        self.buffer = deque(maxlen=capacity)
        self.device = device
        
    def push(self, state: np.ndarray, action: np.ndarray, reward: float, next_state: np.ndarray, done: bool):
        """Saves a transition."""
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Samples a random batch of transitions."""
        transitions = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*transitions)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.FloatTensor(np.array(actions)).to(self.device)
        rewards = torch.FloatTensor(np.array(rewards)).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(np.array(dones)).unsqueeze(1).to(self.device)
        
        return states, actions, rewards, next_states, dones
        
    def __len__(self) -> int:
        return len(self.buffer)
