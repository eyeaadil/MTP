# Phase 8: Predictive Task Scheduling (MDDQN)

## Overview
Phase 8 introduces the core Artificial Intelligence scheduler for the network. Once tasks arrive at the UAVs (and bypass the Cache), they wait in the physical CPU execution queue. The MDDQN (Multi-Discrete Deep Q-Network) AI acts as an intelligent traffic cop, mathematically prioritizing which tasks in the queue should be processed first to minimize the average latency of the network.

## What is Implemented
1. **MDDQN Neural Network:** A Deep Reinforcement Learning (DRL) agent utilizing PyTorch. It features a Multi-Discrete action space, allowing it to schedule multiple tasks simultaneously across parallel CPU cores.
2. **State Space formulation:** The AI reads a 161-dimensional vector representing the instantaneous CPU requirements, delay tolerances, and priority weights of up to 50 queued tasks.
3. **Reward Function:** The mathematical reward strictly penalizes the AI if tasks wait in the queue too long or fail entirely.

## How it Works
1. A UAV has 50 tasks waiting in its queue, but only 8 physical CPU cores.
2. The Digital Twin feeds the parameters of the 50 tasks into the MDDQN.
3. The MDDQN rapidly evaluates the Q-Values (expected future reward) of scheduling each task.
4. It outputs an action vector selecting the 8 most critical, delay-sensitive tasks.
5. Those 8 tasks are pulled out of the queue and sent to Phase 9 for exact CPU resource allocation.

## Expected Output in Graphs
*   **Average Delay vs Number of Users:** This is the primary metric governed by Phase 8. By intelligently prioritizing tasks, the MDDQN minimizes the time tasks spend rotting in the queue.
*   **Training Reward Curve:** A dashboard graph demonstrating the Deep Q-Network successfully converging during its training phase, proving the AI learned the optimal scheduling policy.
