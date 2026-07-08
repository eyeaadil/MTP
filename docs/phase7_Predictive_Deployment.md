# Phase 7: Predictive UAV Deployment

## Overview
Phase 7 introduces physical mobility optimization. Communication quality is strictly dependent on the distance between users and UAVs (path loss grows with distance²), so moving the UAVs to where users are *going to be* is the most effective way to reduce transmission latency and keep users covered. Phase 7 consumes the Phase 4 scenario forecasts and pre-positions the fleet **before** a predicted flash crowd materializes.

## What is Implemented
1. **K-Means Clustering Engine (`kmeans_clustering.py`):** Processes the forecast user distribution (sampled from the probability-weighted Phase 4 scenario mixture) and identifies the spatial centroids where users will congregate.
2. **HKPSO Algorithm (`hkpso.py`):** Hybrid K-Means Particle Swarm Optimization. The K-Means centroids seed the swarm; PSO then optimizes the joint UAV placement under a fitness combining user coverage, flight-distance (energy) penalty, load balance, and inter-UAV collision spacing.
3. **Emergent Flash-Crowd Simulation (`deployment_baselines.py`):** Users *walk* to the predicted event with the Phase 1 mobility model (no teleporting); UAVs fly gradually at 20 m/s paying flight energy from the Phase 1 power model (`POWER_FLIGHT`); per-slot UAV SINR is derived from the mean path loss to associated users, so hovering closer physically shortens uploads through the standard Shannon-rate pipeline (comm queue → compute queue). No hand-coded penalties anywhere.
4. **Honest Forecasting:** The Predictive method plans on the scenario forecast *with a localization error* (±100 m) — it never receives oracle knowledge of the realized event.
5. **Baselines on the identical seeded workload:** Fixed (grid, never moves), Random relocation, and Reactive (re-runs HKPSO on the user positions it *observes*, so it starts flying only after the crowd has already formed).

## How it Works
1. The Digital Twin (Phases 3–4) predicts a flash crowd forming at a hotspot with high probability.
2. At the planning slot, the Predictive method samples future user positions from the scenario mixture, clusters them with K-Means, refines the joint placement with PSO, and dispatches the UAVs.
3. The crowd starts gathering ~20 slots later; the Predictive fleet is already hovering above the area, while the Reactive fleet only detects the density shift after it happens and arrives late — its coverage gap and congestion delay emerge purely from flight physics.
4. Task delay differences emerge from geometry: concentrated crowds under a distant/single UAV suffer low SINR and long queues; the optimized placement spreads load across the fleet at short range.

## Expected Output in Graphs
The dashboard contains only the required figures:
*   **`coverage_over_time.png` (headline):** Coverage ratio per time slot around the event — Predictive rises *before* the crowd arrives; Reactive dips at the event and recovers late; Fixed/Random stay degraded.
*   **`delay_vs_users.png`:** End-to-end task delay vs load per method.
*   **`energy_vs_coverage.png`:** Pareto trade-off — flight energy spent vs post-event coverage achieved; Predictive occupies the high-coverage/low-energy region (one purposeful flight instead of a late scramble).
*   **`deployment_map.png`:** Actual final simulation state — flight vectors from the grid to the optimized placement, coverage discs, real user positions, and the realized event location.
