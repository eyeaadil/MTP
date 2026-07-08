import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from resource_allocation.allocation_env import AllocationEnv
from resource_allocation.std3_agent import STD3Agent
from resource_allocation.replay_buffer import ReplayBuffer

def train():
    print("="*60)
    print("  PHASE 9 — FUTURE-AWARE STD3 TRAINING")
    print("="*60)
    
    num_episodes = 1000
    batch_size = 128
    buffer_capacity = 100000
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    env = AllocationEnv(k_max=8)
    buffer = ReplayBuffer(capacity=buffer_capacity, device=device)
    agent = STD3Agent(state_dim=env.state_dim, action_dim=env.action_dim, device=device)
    
    # Pre-fill buffer
    print("  Pre-filling replay buffer...")
    state = env.reset()
    for _ in range(batch_size * 5):
        action = np.random.rand(env.action_dim)
        action = action / np.sum(action) # Random softmax
        next_state, reward, done, _ = env.step(action)
        buffer.push(state, action, reward, next_state, done)
        if done:
            state = env.reset()
        else:
            state = next_state
            
    # Tracking
    rewards_history = []
    critic_loss_history = []
    actor_loss_history = []
    
    print("\n  Starting Training Loop...")
    for ep in tqdm(range(num_episodes), desc="Episodes"):
        state = env.reset()
        ep_reward = 0.0
        ep_closs = 0.0
        ep_aloss = 0.0
        steps = 0
        
        while True:
            # Noise decreases over time
            add_noise = True if ep < (num_episodes * 0.8) else False
            action = agent.select_action(state, add_noise=add_noise)
            
            next_state, reward, done, _ = env.step(action)
            buffer.push(state, action, reward, next_state, done)
            
            if len(buffer) > batch_size:
                c_loss, a_loss = agent.train(buffer, batch_size)
                ep_closs += c_loss
                if a_loss != 0.0:
                    ep_aloss += a_loss
                    
            state = next_state
            ep_reward += reward
            steps += 1
            
            if done:
                break
                
        rewards_history.append(ep_reward)
        critic_loss_history.append(ep_closs / max(1, steps))
        actor_loss_history.append(ep_aloss / max(1, steps))
        
    print("\n  Training Complete!")
    
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Save Model
    torch.save(agent.actor.state_dict(), os.path.join(results_dir, 'std3_actor.pth'))
    torch.save(agent.critic.state_dict(), os.path.join(results_dir, 'std3_critic.pth'))
    
    df = pd.DataFrame({
        "Episode": np.arange(1, num_episodes + 1),
        "Reward": rewards_history,
        "CriticLoss": critic_loss_history,
        "ActorLoss": actor_loss_history
    })
    csv_path = os.path.join(results_dir, 'training_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"  Metrics saved to {csv_path}\n")

if __name__ == "__main__":
    train()
