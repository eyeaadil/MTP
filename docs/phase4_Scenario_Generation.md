# Phase 4: Generative Scenario Generation

## Overview
Phase 4 elevates the system from deterministic forecasting to probabilistic intelligence. While Phase 3 outputs a single predicted trajectory, relying on a single forecast is brittle in the face of non-linear traffic and random interference spikes. This phase acts as the "Generative-AI Twin", taking the Informer's point-prediction and expanding it into a weighted probability distribution of multiple plausible future scenarios using Monte-Carlo sampling.

## What is Implemented
1. **Generative Monte-Carlo Expansion:** Takes the baseline prediction from Phase 3 and applies variance profiles to generate $N$ (e.g., 200) distinct future network states.
2. **Scenario Distillation & Probability Assignment:** The vast number of generated samples are distilled into actionable categorical futures (e.g., "Baseline", "Hotspot Spike", "Traffic Shift"). Each scenario is assigned a specific probability weight representing the model's confidence.
3. **Hotspot Spatial Projection:** Beyond just aggregate load, the engine projects *where* demand will physically concentrate. This spatial hotspot mapping is critical for the physical movement of UAVs in Phase 7.
4. **Scenario Repository JSON:** The finalized scenarios, their weights, and their predicted hotspot coordinates are compiled into `future_scenarios.json`.

## How it Works
1. Loads the deterministic `predictions.csv` from Phase 3.
2. Simulates stochastic noise and variations on top of the prediction.
3. Evaluates the severity/congestion level of each generated sample.
4. Clusters similar futures together to calculate the discrete probability of specific macro-events occurring.
5. Saves the weighted probabilistic map so downstream layers (Phase 5, 6, 7) can optimize against a *distribution* rather than a single point of failure.

## Expected Output in Graphs
The Scenario Generation dashboard provides a visual map of the probabilistic future:
- **Scenario Probabilities (Bar):** Visualizes the calculated confidence for each generated scenario.
- **Scenario Demands & CPUs (Bar):** Highlights the potential range of load (from best-case to worst-case).
- **Congestion Risk (Pie):** A quick snapshot of network risk levels.
- **Scenario Hotspots (Spatial Scatter):** Maps the predicted user clusters, with marker size proportional to the scenario's probability, explicitly showing where the AI believes demand will physically surge.
