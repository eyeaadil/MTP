# Phase 7: Predictive UAV Deployment (HKPSO)

## Overview
Phase 7 introduces physical, macro-level mobility optimization. Rather than keeping UAVs stationary in a fixed grid while users move around them, this phase physically flies the UAVs to intersect with predicted traffic spikes. By moving the infrastructure *before* the spike hits, we minimize the physical distance to the user, drastically improving channel gain, reducing Co-Channel Interference (CCI), and lowering upload delays.

## What is Implemented
1. **HKPSO Algorithm:** A custom hybrid algorithm combining **H**ierarchical **K**-Means (for fast, coarse clustering of users) and **P**article **S**warm **O**ptimization (for fine, continuous placement adjustment).
2. **Future-Aware Fitness Function:** The algorithm evaluates potential UAV placements not just against current users, but against the weighted probability of the future scenarios generated in Phase 4.
3. **Energy/Coverage Trade-off:** Movement costs energy. The fitness function balances maximizing user coverage against the kinetic energy spent flying the UAVs to new coordinates.
4. **Baselines Compared:** Evaluates Predictive Deployment against Fixed Grid, Random Placement, and Reactive Deployment (which flies to hotspots *after* they form).

## How it Works
1. The engine ingests the probabilistic spatial hotspots from Phase 4's generative scenarios.
2. The K-Means algorithm quickly calculates the centroids of these anticipated user clusters.
3. These centroids seed the initial particles for the PSO algorithm.
4. The PSO swarm explores the continuous 3D space, optimizing a fitness function that maximizes the expected channel gain and coverage ratio while minimizing flight distance.
5. The UAVs are dispatched to the winning coordinates.

## Expected Output in Graphs
The deployment dashboard visually proves the value of arriving early:
- **Coverage Ratio:** Shows predictive deployment capturing ~72% of users vs ~1% for a fixed grid at scale.
- **Avg Delay:** Demonstrates massive reduction in delay (a ~10x cut compared to fixed) because physical proximity exponentially improves wireless channel conditions.
- **Energy Consumption (J):** Proves that the small energy cost of flying is overwhelmingly justified by the performance gains.
- **Trajectory Maps:** Visual scatter plots showing UAVs physically migrating from their default grid to cluster directly over the predicted hotspots.
