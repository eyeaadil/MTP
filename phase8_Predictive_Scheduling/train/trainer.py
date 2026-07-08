import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from models.mddqn import MDDQN

class Trainer:
    """
    Handles the Double DQN training loop for the MDDQN.
    Implements soft updates for the target network.
    """
    def __init__(self, state_dim: int, num_users: int, device: str = 'cpu'):
        self.device = device
        self.num_users = num_users
        
        # Online and Target Networks
        self.q_online = MDDQN(state_dim, num_users).to(device)
        self.q_target = MDDQN(state_dim, num_users).to(device)
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.eval()
        
        self.optimizer = optim.Adam(self.q_online.parameters(), lr=1e-4)
        self.loss_fn = nn.MSELoss()
        
        # Hyperparameters
        self.gamma = 0.99
        self.tau = 0.005 # Soft update parameter
        
    def get_action(self, state: np.ndarray, mask: np.ndarray, epsilon: float, o_max: int) -> np.ndarray:
        """
        Epsilon-greedy action selection with masking.
        We select the top 'o_max' users with the highest Q-values among the valid masked users.
        """
        action = np.zeros(self.num_users)
        
        # If all masked out, return empty action
        if np.sum(mask) == 0:
            return action
            
        if np.random.rand() < epsilon:
            # Random selection among valid users
            valid_indices = np.where(mask == 1)[0]
            num_to_select = min(o_max, len(valid_indices))
            if num_to_select > 0:
                selected = np.random.choice(valid_indices, num_to_select, replace=False)
                action[selected] = 1.0
        else:
            # Greedy selection
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_online(state_t).squeeze(0).cpu().numpy()
                
                # Apply Mask (Set invalid actions to -1e9)
                q_values[mask == 0] = -1e9
                
                # Get indices of top o_max Q-values
                # Only consider indices where Q-value is not -1e9
                valid_count = int(np.sum(mask))
                num_to_select = min(o_max, valid_count)
                
                if num_to_select > 0:
                    selected = np.argsort(q_values)[-num_to_select:]
                    action[selected] = 1.0
                    
        return action
        
    def train_step(self, states, actions, rewards, next_states, dones):
        """
        Double DQN Update Step.
        y = r + gamma * Q_target(s', argmax Q_online(s'))
        """
        # We need to map the multi-discrete action back. 
        # For simplicity in this MDDQN architecture, we treat the Q-values as independent estimators
        # for the value of scheduling each user.
        # Loss = MSE(Q_online(s)[action==1], y)
        
        # Current Q-values
        q_online_curr = self.q_online(states)
        
        # Double DQN Target
        with torch.no_grad():
            q_online_next = self.q_online(next_states)
            q_target_next = self.q_target(next_states)
            
            # Action selection from online network (independent greedy for valid)
            # In training, we don't strictly enforce mask for the target, we just want to learn Q-values
            best_actions = torch.argmax(q_online_next, dim=1, keepdim=True)
            max_q_target = q_target_next.gather(1, best_actions)
            
            # y = r + gamma * max_Q * (1 - done)
            targets = rewards + self.gamma * max_q_target * (1 - dones)
            
        # We only update the Q-values for the users we ACTUALLY selected in the transition
        # But wait, action is multi-discrete (k-hot vector). 
        # We broadcast the target to all selected actions and compute average loss.
        loss = 0.0
        batch_size = states.size(0)
        
        for i in range(batch_size):
            selected = torch.where(actions[i] == 1.0)[0]
            if len(selected) > 0:
                q_selected = q_online_curr[i, selected]
                target_val = targets[i].expand_as(q_selected)
                loss += self.loss_fn(q_selected, target_val)
                
        if isinstance(loss, float): # No valid actions in batch
            return 0.0
            
        loss = loss / batch_size
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Soft update target
        self._soft_update()
        
        return loss.item()
        
    def _soft_update(self):
        """theta_target = tau * theta_online + (1 - tau) * theta_target"""
        for target_param, online_param in zip(self.q_target.parameters(), self.q_online.parameters()):
            target_param.data.copy_(self.tau * online_param.data + (1.0 - self.tau) * target_param.data)
