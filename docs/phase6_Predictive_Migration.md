# Phase 6: Hybrid Predictive Service Migration

## Overview
Phase 6 implements a robust **Hybrid Intelligence Migration Engine**. If Phase 5 proactively prepares data, Phase 6 proactively *moves* active computations. Instead of waiting for a user to walk out of range or for a UAV to suffer a CPU overload—which triggers a catastrophic connection drop and restart—this module anticipates the failure and seamlessly migrates the service container to an optimal neighbor UAV.

## What is Implemented
1. **Hybrid Trigger System:** 
   - **Proactive Anticipation:** Uses Phase 4's generative scenarios to predict which UAVs will spike in CPU utilization in the near future, flagging them for proactive offloading.
   - **Reactive Fallback:** Acts as a safety net. If an unpredicted spike pushes a UAV past 95% CPU, reactive migration is immediately triggered.
2. **Cost-Benefit Replanning Engine:** Migration is not free. The engine calculates a rigorous cost-benefit analysis weighing the physical **mesh relay distance penalty** (the time cost of transferring a large container over the wireless mesh) against the queueing delay the task would suffer if it stayed on the congested UAV.
3. **Cache-Aware Synchronization:** Tightly integrated with Phase 5. If the target UAV already has the required service cached, the mesh migration cost drops significantly.
4. **Baseline Comparisons:** The hybrid engine is compared against "No Migration," "Strictly Reactive" (which causes ping-pong thrashing), and "Random Migration" baselines.

## How it Works
1. Each time slot, the engine queries the Digital Twin and the Informer forecasts to identify impending CPU overloads.
2. For congested UAVs, it evaluates all active tasks to find the best migration candidates (usually long-running or deadline-sensitive tasks).
3. It evaluates all neighbor UAVs, computing the physical mesh distance and checking their cache registries.
4. It performs the cost-benefit analysis. If the mesh delay is smaller than the predicted queueing delay, the migration executes.
5. Reactive safety triggers handle any instantaneous spikes not caught by the forecast.

## Expected Output in Graphs
The Phase 6 migration dashboard visually confirms the necessity of anticipating failures:
- **Avg Delay:** Proves that hybrid predictive migration provides the lowest end-to-end delay (e.g., ~107s at scale), while strictly reactive migration is often worse than doing nothing (~254s) due to panicked, late migrations.
- **Load Balance:** Demonstrates how the algorithm smooths CPU utilization across the mesh.
- **Migration Cost:** Tracks the backhaul/mesh bandwidth spent on migrations, proving the engine spends its bandwidth budget efficiently and avoids thrashing.
