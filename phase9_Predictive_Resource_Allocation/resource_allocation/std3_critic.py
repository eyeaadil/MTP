import torch
import torch.nn as nn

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
