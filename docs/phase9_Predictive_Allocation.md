# Phase 9: Predictive Resource Allocation (STD3)

## Overview
Phase 9 handles continuous, microscopic CPU allocation. While Phase 8 (MDDQN) acts as a traffic cop determining *which* tasks get into the processor, Phase 9 (STD3) acts as the system kernel, deciding *exactly how much CPU power* (a continuous decimal percentage) each of those scheduled tasks should receive to maximize efficiency.

## What is Implemented
1. **STD3 Neural Network (`std3_agent.py`):** The Soft-Twin Delayed Deep Deterministic Policy Gradient algorithm. This is a highly advanced, actor-critic Deep Reinforcement Learning model designed specifically to output continuous action vectors (e.g., percentages between 0.0 and 1.0).
2. **Actor-Critic Architecture:** The "Actor" network proposes a specific CPU percentage allocation for a task. The "Critic" network evaluates that proposal based on the task's latency requirements and the UAV's overall CPU capacity constraint.
3. **Soft-Twin Updates:** Implements target networks with polyak averaging (soft updates) to ensure mathematical stability during the highly volatile training process.

## How it Works
1. Phase 8 passes a list of 8 high-priority tasks to the UAV's CPU.
2. The STD3 model reads the exact computational requirement (Megacycles) of each task.
3. The model outputs a continuous allocation vector, for example: `[0.30, 0.15, 0.05, 0.20, 0.10, 0.10, 0.05, 0.05]`.
4. This means Task 1 receives exactly 30% of the UAV's CPU clock speed, while Task 3 only receives 5%.
5. This prevents the traditional error of allocating equal CPU power to unequal tasks, eliminating processing bottlenecks.

## Expected Output in Graphs
*   **Load Balance Index vs Number of Users:** A bar chart comparing the variance of CPU queues across the network. Because STD3 allocates CPU power perfectly proportionally to task requirements, the variance is minimized, resulting in the lowest Load Balance Index for the Proposed Framework.
*   **Actor/Critic Loss Curve:** Training dashboard graphs proving the continuous policy gradient successfully optimized without catastrophic forgetting.
