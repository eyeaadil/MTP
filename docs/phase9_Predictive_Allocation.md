# Phase 9: Future-Aware STD3 Resource Allocation

## Overview
Phase 9 is the final Continuous Execution layer of the predictive pipeline. Once Phase 8 determines *which* tasks are allowed to upload, Phase 9 determines *what fraction* of the UAV's CPU clock cycles each uploaded task receives. In an environment with Pareto heavy-tailed workloads, treating all tasks equally guarantees deadline failures. This phase uses an advanced continuous Reinforcement Learning algorithm to dynamically allocate CPU fractions to hit strict deadlines.

## What is Implemented
1. **STD3 Architecture (Softmax Twin-Delayed DDPG):**
   - **Softmax Actor:** The output layer of the actor network applies a Softmax function, mathematically guaranteeing that the assigned CPU fractions for all running tasks sum to exactly 1.0 (preventing impossible over-allocation).
   - **Twin Delayed DDPG (TD3):** Combats the overestimation bias of standard DDPG by using two critic networks (taking the minimum of their Q-values) and delaying the actor updates.
2. **35-Dimensional Future-Aware State Space:** The agent fuses the instantaneous urgencies of the tasks (time remaining until deadline), the physical UAV load, the Informer predictions, and the Generative Scenario probabilities into a single massive observation vector.
3. **Reward Engineering:** Penalizes deadline misses heavily, rewards throughput, and offers bonuses for finishing tasks right before a predicted traffic surge.
4. **Baselines Compared:** Evaluates against Equal Allocation, Random Allocation, and non-predictive Base_STD3.

## How it Works
1. Similar to Phase 8, `main_train.py` trains the continuous policy over thousands of episodes.
2. In each time slot, the UAV evaluates all tasks currently in its processing queue.
3. The STD3 agent outputs a continuous vector (e.g., `[0.1, 0.7, 0.2]`), directing 70% of the CPU to the second task.
4. The simulation processes the tasks using these fractions. If a heavy-tailed Pareto task is blocking the queue, the agent learns to starve it momentarily to push through smaller, urgent tasks.

## Expected Output in Graphs
The Phase 9 evaluation dashboard provides visual proof of intelligent continuous control:
- **Training Convergence:** Reward climbing from massive negatives to steady positives, alongside decreasing Critic Loss.
- **Success & Failure Rates:** Proves the Future-Aware STD3 hits the highest success rate (~83%) in a highly congested baseline.
- **Allocation Stacked Area Charts:** The most compelling visual. It shows how "Equal" allocation draws flat, straight lines, while "Future-Aware STD3" creates sharp, jagged spikes as it dynamically routes 100% of the CPU to specific tasks right before deadlines or predicted network surges.
