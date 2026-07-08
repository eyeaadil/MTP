# Phase 2: Digital Twin & Monitoring

## Overview
Phase 2 builds the **Perception Layer** of the framework. It creates a live virtual replica ("Digital Twin") of the physical UAV-MEC network built in Phase 1. This Twin acts as the "brain's memory," allowing downstream artificial intelligence models (like the Informer in Phase 3) to reason globally about the network's state without the high communication overhead of querying every individual physical UAV continuously.

## What is Implemented
1. **Telemetry Agents:** Scripts simulating monitoring daemons that scrape granular state data (CPU utilization, queue lengths, active tasks, bandwidth) from the Physical Simulator.
2. **Central Twin State Registry:** A synchronized state manager that aggregates telemetry from all UAVs and Users into a unified global view.
3. **Sync Error Simulation:** The Twin is not magic—it acknowledges the speed of light and network latency. We model **sync delay**, where the Twin's state slightly lags behind the ground-truth physical state, ensuring that downstream AI learns to be robust to imperfect, slightly stale data.
4. **Data Export for Machine Learning:** The Twin exports its historical state as rich JSON/CSV datasets (`twin_state_history_Nusers.csv`). This structured time-series data is the exact input corpus required to train the Generative AI forecasting models.

## How it Works
1. The Physical Simulator steps forward in time.
2. At configured intervals, the Twin polls the physical entities.
3. The Twin records the spatial coordinates of UAVs/Users, current CPU loads, channel SINR, and backhaul status.
4. A consistency check is run to evaluate the mismatch between the Twin's cached state and the instantaneous physical state.

## Expected Output in Graphs
The Phase 2 dashboard generates a series of graphs at multiple scales (up to 500+ users) proving the Twin is a highly accurate, low-overhead mirror.
- **Twin vs Real CPU / Throughput / Delay:** Visual overlays proving the Twin accurately tracks physical performance with only minor update-lag.
- **Network Load Dynamics:** Captures the raw bursty task arrival signal (now driven by the MMPP models).
- **Sync Error & Consistency:** Demonstrates that even at 500 users, consistency remains near 100%, proving the Twin is a trustworthy source of truth for the decision engine.
