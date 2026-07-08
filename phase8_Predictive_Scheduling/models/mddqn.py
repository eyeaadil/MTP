import torch
import torch.nn as nn

class MDDQN(nn.Module):
    """
    Multi-Discrete Deep Q-Network.
    Input: State (Current physical + Future Generative + Scenario probs)
    Hidden: 512 -> 256 -> 128
    Output: Q-values for each user (representing the value of scheduling them)
    """
    def __init__(self, state_dim: int, num_users: int):
        super(MDDQN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_users) # Output is N Q-values
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass to compute Q-values."""
        return self.network(state)
