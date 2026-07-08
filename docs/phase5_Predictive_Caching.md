# Phase 5: Predictive Cooperative Caching

## Overview
Phase 5 is the first of the *Action Layers*. Relying on the probabilistic future scenarios generated in Phase 4, this module decides which service containers to cache on which UAVs *before* the users actually request them. It directly counters the massive "Cold-Start Penalties" introduced in Phase 1 by pre-loading high-probability tasks, drastically reducing cloud backhaul costs and processing delays.

## What is Implemented
1. **Scenario-Driven Popularity Mapping:** Ingests `future_scenarios.json` to identify which specific services (via Zipf distribution) are most likely to be requested in specific spatial areas in the near future.
2. **Predictive Scoring:** Ranks services by calculating a score that weighs the predicted popularity of a service against the probability of the scenario occurring.
3. **Cooperative Caching Logic:** Storage limits on UAVs are hard caps. If UAV A's cache is full but UAV B has space, the system employs cooperative caching, allowing UAV A to access UAV B's cache over the mesh relay, which is faster than full cloud backhaul.
4. **Baseline Comparisons:** The predictive engine is benchmarked against standard caching algorithms: Random Caching, Least Recently Used (LRU), and Least Frequently Used (LFU).

## How it Works
1. Loads the Phase 4 scenario distribution.
2. Calculates a predictive popularity score for all services in the catalog.
3. Sorts services by score and packs them into the UAV storage capacities.
4. When simulation begins, if a user requests a service that is cached locally (or cooperatively), the Phase 1 Cold-Start penalty is bypassed. If not, the system suffers a heavy cache-miss delay.

## Expected Output in Graphs
The Phase 5 caching dashboard explicitly proves the superiority of predictive placement over reactive baselines:
- **Hit Ratio by Method & Hit Ratio vs Users:** Demonstrates that predictive placement achieves high hit ratios (~71%) and, crucially, *maintains* that ratio as scale increases, whereas reactive methods degrade.
- **Cloud Backhaul (GB):** Shows the massive reduction in required cloud downloads.
- **Avg Delay:** Visualizes the direct impact of avoiding the Phase 1 Cold-Start penalties.
