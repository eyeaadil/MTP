# Phase 2: Digital Twin Construction

## Overview
Phase 2 introduces the **Generative Digital Twin (GDT)**. In a traditional network, if an AI scheduler wants to optimize the network, it has to constantly query the physical UAVs, causing massive communication overhead and delay. The Digital Twin solves this by creating a perfect, synchronized virtual replica of the physical environment in a centralized server.

## What is Implemented
1. **State Synchronization Engine (`global_state.py`):** A centralized memory store that tracks the instantaneous parameters of the Physical Simulator.
2. **Historical Time-Series Logger:** A mechanism that records the network state across continuous time slots to build a historical dataset.
3. **Data Features Captured:**
   - Physical coordinates of all UAVs and Hotspots.
   - Live CPU Queue lengths of every UAV.
   - Cache hit ratios and task request frequencies.

## How it Works
At the end of every physical time slot ($t$), the Physical Simulator broadcasts its state to the Digital Twin. The Digital Twin maps these physical properties into vectorized memory arrays. When the AI models (in Phases 3, 4, 8, and 9) need to make decisions, they query the *Virtual Twin* instead of the physical UAVs. This allows the AI to run thousands of complex simulations instantly with zero physical network overhead.

## Expected Output in Graphs
Because the Digital Twin is an architectural middleware layer rather than an optimization algorithm, its primary output is data consistency.
*   **Validation Output:** Mathematical synchronization error logs showing $Error \approx 0$, proving that the Virtual State perfectly matches the Physical State before AI forecasting begins.
