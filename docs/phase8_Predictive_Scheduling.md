# Phase 8: Future-Aware MDDQN Scheduling

## Overview
Phase 8 tackles the challenge of Uplink Bandwidth Contention in a highly congested, Co-Channel Interference (CCI) heavy environment. A UAV's OFDMA channels can only serve a strict subset of users per time slot. This phase uses Reinforcement Learning (RL) to decide *which* users get to transmit, acting as an intelligent gatekeeper to maximize data volume while ensuring queues are cleared before forecasted traffic spikes arrive.

## What is Implemented
1. **MDDQN Architecture:** Implemented a **M**ulti-**D**iscrete **D**ouble **D**eep **Q**-**N**etwork. Because we must select multiple users simultaneously, standard DQN (which selects one action) fails. MDDQN solves this by outputting independent Q-values for multiple discrete action branches.
2. **Action Masking:** A critical optimization where the network artificially assigns `-1e9` to the Q-values of users who currently have no pending tasks. This forces the RL agent to only explore valid actions, drastically speeding up convergence.
3. **Future-Aware State & Reward:** 
   - **State:** Ingests not just current queues and SINR, but the Informer's forecast from Phase 3.
   - **Reward:** Provides massive bonus points (+10) for successfully transmitting data right before a predicted traffic spike, teaching the agent the concept of pre-emptive clearing.
4. **Baselines Compared:** Evaluates against Round-Robin, FCFS, Random, and a non-predictive Base_MDDQN.

## How it Works
1. In the `main_train.py` script, the MDDQN interacts with the simulated environment over 1000 episodes.
2. At each step, it observes the state (queues, SINR, future demand).
3. It selects an action matrix (a binary vector indicating which users transmit).
4. The environment executes the transmission, calculating actual throughput and delays.
5. The agent receives a reward and updates its target networks via backpropagation.
6. In `main_eval.py`, the fully trained policy is frozen and evaluated against heuristic baselines.

## Expected Output in Graphs
The training and evaluation dashboards prove the RL agent's effectiveness:
- **Training Reward & Loss:** Shows the moving average of rewards steadily climbing and stabilizing, proving successful convergence.
- **Throughput Volume:** Demonstrates that the `Future_Aware_MDDQN` pushes the highest volume of megabytes through the bottleneck compared to FCFS or Round-Robin.
- **Success vs Volume Tradeoff:** Highlights that while heuristic methods might succeed on simple metrics, the MDDQN uniquely learns to maximize the *total weight* of data processed before catastrophic congestion hits.
