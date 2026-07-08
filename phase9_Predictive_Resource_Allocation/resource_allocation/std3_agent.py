import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from .std3_actor import STD3Actor
from .std3_critic import STD3Critic

class STD3Agent:
    """
    Softmax Twin Delayed DDPG Agent.
    Implements Delayed Actor Updates and Twin Critics.
    """
    def __init__(self, state_dim: int, action_dim: int, device: str = 'cpu'):
        self.device = device
        self.action_dim = action_dim
        
        # Actor
        self.actor = STD3Actor(state_dim, action_dim).to(device)
        self.actor_target = STD3Actor(state_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)
        
        # Critic
        self.critic = STD3Critic(state_dim, action_dim).to(device)
        self.critic_target = STD3Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)
        
        self.tau = 0.005
        self.gamma = 0.99
        self.policy_noise = 0.05 # Noise added to target actions
        self.noise_clip = 0.1
        self.policy_delay = 2
        
        self.total_it = 0
        
    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action = self.actor(state_t).squeeze(0).cpu().numpy()
            
        if add_noise:
            # Add Gaussian noise, but must maintain Softmax property!
            # Since action is Softmax output, we add noise in logits space or just re-normalize
            noise = np.random.normal(0, self.policy_noise, size=self.action_dim)
            action = action + noise
            action = np.clip(action, 1e-6, 1.0)
            action = action / np.sum(action) # Re-normalize
            
        return action
        
    def train(self, replay_buffer, batch_size=128):
        self.total_it += 1
        
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)
        
        with torch.no_grad():
            # Select action according to policy and add clipped noise
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            
            next_action = self.actor_target(next_state) + noise
            next_action = torch.clamp(next_action, 1e-6, 1.0)
            # Re-normalize across batch to keep Softmax constraint
            next_action = next_action / next_action.sum(dim=1, keepdim=True)
            
            # Compute target Q-value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * self.gamma * target_Q
            
        # Get current Q estimates
        current_Q1, current_Q2 = self.critic(state, action)
        
        # Compute critic loss
        critic_loss = nn.MSELoss()(current_Q1, target_Q) + nn.MSELoss()(current_Q2, target_Q)
        
        # Optimize critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        actor_loss = 0.0
        
        # Delayed policy updates
        if self.total_it % self.policy_delay == 0:
            # Compute actor loss
            pi_action = self.actor(state)
            # STD3 uses Softmax so pi_action is already valid
            actor_loss = -self.critic.get_q1(state, pi_action).mean()
            
            # Optimize actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # Update target networks
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                
            actor_loss = actor_loss.item()
            
        return critic_loss.item(), actor_loss
