# Phase 10: Unified Decision Engine & End-to-End Evaluation

## Overview
Phase 10 is the culminating capstone of the entire research project. It takes the individual, isolated AI models from Phases 3-9 and unifies them into a single, cohesive engine that orchestrates a massive-scale network simulation (up to 5,000 users). It physically bottlenecks the AI against hardware limitations to prove the framework's validity.

## What is Implemented
1. **Unified Orchestrator (`orchestration.py`):** A fast-forward simulation engine that loops through discrete time slots, triggering the Digital Twin, forecasting, caching, migration, deployment, scheduling, and allocation in precise mathematical order.
2. **Massive Scale Micro-Clustering:** To simulate 5,000 users in O(1) time without crashing the server, the engine groups users into micro-clusters (50 users each). The pre-trained PyTorch AI models (MDDQN and STD3) are then utilized to perform ultra-fast inference on these clusters.
3. **Hardware Capacity Bottlenecks (`action_executor.py`):** The core physical constraint of the simulation. Regardless of how many tasks the AI schedules, the simulation mathematically caps execution at the physical limit of the UAVs (e.g., 300 tasks per slot for 5 UAVs). This forces the engine to drop tasks if it is poorly optimized.
4. **End-to-End Metrics Collector (`metrics_manager.py`):** An analytical engine that aggregates raw outputs (cache hits, dropped tasks, migration failures, and processing times) into final, publication-ready percentages.

## How it Works
1. The engine reads a configuration (e.g., 5000 users, 5 UAVs).
2. It generates massive congestion (thousands of concurrent tasks).
3. The Predictive Cache absorbs as many tasks as possible.
4. Predictive Migration attempts to balance the remaining tasks, occasionally dropping them if the physical distance between UAVs is too large (simulating wireless failure).
5. The remaining tasks hit the CPU queues. If the number of tasks exceeds the hardware capacity limit, the overflow is dropped, incurring a massive 5.0-second delay penalty (simulating a user timing out).

## Expected Output in Graphs
Phase 10 generates the final, definitive mathematical curves that prove the framework's superiority.
*   **Task Success Rate vs Users:** A curve demonstrating how standard methods plummet to 10% success under hardware congestion, while the Proposed Framework maintains ~85-100% success by caching tasks before they hit the bottleneck.
*   **System Throughput vs Users:** Demonstrates linear scaling for the Proposed Framework, proving caching bypasses CPU limits, while standard methods flatline against hardware ceilings.
*   **Average Delay vs Users:** A curve incorporating survivorship-bias timeouts, proving the Proposed Framework maintains sub-second latency while reactive methods crash into 5+ second timeouts.
