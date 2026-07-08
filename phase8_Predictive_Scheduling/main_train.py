import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from environment.scheduling_env import SchedulingEnv
from memory.replay_buffer import ReplayBuffer
from train.trainer import Trainer

def train():
    print("="*60)
    print("  PHASE 8 — FUTURE-AWARE MDDQN TRAINING")
    print("="*60)
    
    # Hyperparameters from paper
    num_episodes = 1000
    batch_size = 128
    buffer_capacity = 100000
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    env = SchedulingEnv(num_users=50, o_max=8)
    buffer = ReplayBuffer(capacity=buffer_capacity, device=device)
    trainer = Trainer(state_dim=env.state_dim, num_users=env.num_users, device=device)
    
    # Tracking
    rewards_history = []
    loss_history = []
    
    # Pre-fill buffer slightly (Random Exploration)
    print("  Pre-filling replay buffer...")
    state = env.reset()
    for _ in range(batch_size * 5):
        mask = env.get_action_mask()
        action = trainer.get_action(state, mask, epsilon=1.0, o_max=env.o_max)
        next_state, reward, done, _ = env.step(action)
        buffer.push(state, action, reward, next_state, done)
        if done:
            state = env.reset()
        else:
            state = next_state
            
    print("\n  Starting Training Loop...")
    for ep in tqdm(range(num_episodes), desc="Episodes"):
        state = env.reset()
        ep_reward = 0.0
        ep_loss = 0.0
        steps = 0
        
        while True:
            mask = env.get_action_mask()
            action = trainer.get_action(state, mask, epsilon, env.o_max)
            
            next_state, reward, done, _ = env.step(action)
            buffer.push(state, action, reward, next_state, done)
            
            # Train
            if len(buffer) > batch_size:
                b_states, b_actions, b_rewards, b_next_states, b_dones = buffer.sample(batch_size)
                loss = trainer.train_step(b_states, b_actions, b_rewards, b_next_states, b_dones)
                ep_loss += loss
                
            state = next_state
            ep_reward += reward
            steps += 1
            
            if done:
                break
                
        # Decay epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
        rewards_history.append(ep_reward)
        loss_history.append(ep_loss / max(1, steps))
        
    print("\n  Training Complete!")
    
    # Save Model and Data
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    model_path = os.path.join(results_dir, 'mddqn_model.pth')
    torch.save(trainer.q_online.state_dict(), model_path)
    print(f"  Model saved to {model_path}")
    
    df = pd.DataFrame({
        "Episode": np.arange(1, num_episodes + 1),
        "Reward": rewards_history,
        "Loss": loss_history
    })
    csv_path = os.path.join(results_dir, 'training_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"  Metrics saved to {csv_path}\n")

if __name__ == "__main__":
    train()
