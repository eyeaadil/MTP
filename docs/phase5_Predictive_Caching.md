# Phase 5: Predictive Cooperative Caching

## Overview
Phase 5 is the primary defense mechanism against CPU congestion. By storing highly requested services directly on the UAVs *before* the users request them, the network serves those tasks straight from cache memory — **bypassing the upload + CPU execution pipeline entirely** — which slashes average delay, raises the deadline-success rate, and saves cloud backhaul traffic.

## What is Implemented
1. **Trend-Aware Popularity Forecast (`cache_decision_engine.py`):** A Holt double-exponential-smoothing estimator learns per-service demand *level and trend* online from the Digital Twin's request stream and extrapolates 12 slots ahead (the Phase 3/4 horizon). This is a genuine popularity *prediction* — no oracle knowledge of the workload generator is used. Under the non-stationary demand of real networks it decisively beats frequency counting: LFU's lifetime counters keep serving yesterday's hits (cache pollution) while the forecaster promotes rising content before its raw counts catch up and demotes fading content early.
2. **Cooperative Placement with Adaptive Replication:** A two-pass greedy planner first places each forecast-popular service **exactly once** across the network (de-duplicated coverage — neighbor lookups make it reachable from every UAV), then spends leftover capacity replicating the hottest services for faster local hits.
3. **Scenario-Steered Replanning:** The Phase 4 scenarios set the planner's cadence — if high-congestion futures are probable (probability ≥ 20%), the caches are re-planned more frequently so they are pre-warmed *before* the predicted surge arrives.
4. **Cooperative-Aware Eviction + Admission Control:** On a cloud miss, eviction prefers **replicas** (services another UAV still holds — network coverage is preserved, a future request degrades only to a neighbor hit); unique copies are evicted only if the incoming service's forecast popularity beats theirs, otherwise the fetch is not admitted into cache.
5. **Realistic Non-Stationary Workload:** On top of crowd-scaled interest communities, popularity **drifts** (the ranking rotates every 25 slots) and per-epoch **trending events** make random services go viral — the demand dynamics real edge networks face.
6. **Baselines:** Random, LRU, and LFU replacement policies, all evaluated on the *identical seeded workload* (same user positions, mobility, arrivals, channel fading, and popularity drift schedule) for a fair comparison.

## How it Works
1. Every slot, users move (hotspot-biased mobility), associate to the nearest UAV, and generate Zipf-distributed service requests (NHPP arrival rate), exactly as in Phases 1–2. On top of the global Zipf, each user belongs to an **interest community** (the number of communities scales with the population, e.g. 2 communities at 100 users up to 10 at 500) and mixes 50% mainstream + 50% community-specific preferences. Larger crowds therefore bring more diverse niche demand, flattening the aggregate popularity — so growing the user count genuinely stresses the fixed cache capacity instead of merely replaying the same request mix at higher volume.
2. Each request is resolved through the cooperative hierarchy: **Local Hit** (~10 ms) → **Neighbor Hit** (~50 ms UAV-UAV link) → **Cloud Miss** (~500 ms backhaul).
3. On a hit, the task completes with only its radio delay plus the cache latency — no upload queuing, no CPU queuing. On a miss, the task traverses the full Phase 1 pipeline (comm queue → upload → compute queue → CPU) plus the backhaul fetch latency.
4. The Proposed method continuously updates its EWMA popularity forecast and periodically rebuilds the cooperative placement, so the caches are warm before demand materializes.

## Expected Output in Graphs
The dashboard contains only the required figures:
*   **`hit_ratio_vs_cache_size.png` (headline):** As per-UAV capacity grows from 2 GB to 20 GB, the cooperative hit ratio climbs; the Proposed predictive method dominates because its placement is de-duplicated and demand-aware rather than reactive.
*   **`hit_ratio_vs_users.png`:** Hit-ratio scalability as load grows from 100 to 500 users.
*   **`avg_delay_vs_users.png`:** End-to-end task delay — the direct system-performance benefit of serving hits from cache instead of the CPU queue.
*   **`backhaul_vs_users.png`:** Cloud backhaul traffic saved by the higher hit ratios.
