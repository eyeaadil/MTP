import torch
import torch.nn as nn
import torch.nn.functional as F

class STD3Actor(nn.Module):
    """
    Actor Network for STD3.
    Outputs a continuous vector of length K.
    A Softmax layer is applied at the end so sum(actions) = 1.0.
    """
    def __init__(self, state_dim: int, action_dim: int):
        super(STD3Actor, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        raw_output = self.network(state)
        # Apply Softmax to enforce \sum \beta_{m,k} = 1
        return F.softmax(raw_output, dim=-1)

class STD3Critic(nn.Module):
    """
    Twin Critic Network for STD3.
    Takes [state, action] and outputs Q1 and Q2.
    """
    def __init__(self, state_dim: int, action_dim: int):
        super(STD3Critic, self).__init__()
        
        # Critic 1
        self.q1_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Critic 2
        self.q2_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, state: torch.Tensor, action: torch.Tensor):
        sa = torch.cat([state, action], dim=1)
        q1 = self.q1_net(sa)
        q2 = self.q2_net(sa)
        return q1, q2
        
    def get_q1(self, state: torch.Tensor, action: torch.Tensor):
        sa = torch.cat([state, action], dim=1)
        return self.q1_net(sa)
