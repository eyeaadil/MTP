# Phase 6: Predictive Service Migration

## Overview
Phase 6 handles localized spatial congestion. Even with a good cache, a massive flash crowd of users in one physical location will overwhelm the local UAV's CPU. Predictive Migration solves this by physically transferring computing tasks from an overloaded UAV to a neighboring idle UAV via a wireless backhaul link *before* the local queue overflows.

## What is Implemented
1. **Migration Logic Manager (`migration_manager.py`):** The core routing algorithm that analyzes CPU queue arrays and triggers task handovers.
2. **Backhaul Penalty Physics:** Moving a task between UAVs incurs a transmission delay and a potential drop probability based on the physical Euclidean distance between the two UAVs. 
3. **Proactive Queue Balancing:** Mathematical logic that compares every UAV's queue to the network average (e.g., $Queue_i > Avg \times 1.5$) to detect hotspots.

## How it Works
1. The Digital Twin predicts that UAV #1 will have a queue overflow in the next time slot due to an incoming traffic spike.
2. The Migration module scans the network and identifies UAV #4, which is currently idle.
3. The framework calculates the Euclidean distance between UAV #1 and UAV #4 to ensure the backhaul transmission delay is acceptable and the link is stable.
4. The tasks are migrated from UAV #1 to UAV #4.
5. **Survivorship & Timeouts:** If a framework lacks predictive migration (e.g., Reactive MEC), the overflowing tasks are simply dropped, incurring a massive 5.0s timeout penalty for the users.

## Expected Output in Graphs
*   **Ablation Study (Migration Success Bar Chart):** A bar chart proving that methods without predictive migration (Case 1 and 4) drop tasks (0% migration success). Methods that attempt migration (Cases 2, 3, 5) achieve ~95% success. The ~5% failure rate represents realistic physics where the wireless backhaul link drops due to physical distance between the UAVs.
