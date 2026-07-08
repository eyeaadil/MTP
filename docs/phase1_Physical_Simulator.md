# Phase 1: Physical UAV-MEC Simulator

## Overview
Phase 1 serves as the foundational "Real World" environment for the entire research project. Before any Digital Twin or Artificial Intelligence can be introduced, there must be a rigorous, physics-based simulation of a network of Unmanned Aerial Vehicles (UAVs) acting as Mobile Edge Computing (MEC) servers for ground users.

## What is Implemented
1. **Network Topology Entity Models:** Defined the data structures for `UAV` nodes, `User` devices, and computational `Task` objects.
2. **Euclidean Spatial Physics:** Implemented a continuous 2D/3D coordinate system where the physical distance between a User and a UAV determines the communication delay (using the speed of light and bandwidth constants).
3. **Task Generation (Zipf Distribution):** Users do not generate tasks randomly. They follow a Zipf distribution (where a few specific tasks/videos are requested highly often), simulating real-world application request patterns.
4. **Computational Queuing Engine:** Implemented hard physical CPU limitations. Each UAV has a specific CPU cycle capacity per time slot. Tasks are placed in First-In-First-Out (FIFO) queues. If a queue overflows, the task is mathematically dropped.

## How it Works
The simulator runs in discrete **Time Slots** (e.g., $t=1, t=2$). During each time slot:
1. Users generate tasks based on their active probability.
2. The simulator calculates the Euclidean distance to the nearest UAV and assigns the task.
3. The UAV places the task in its queue.
4. The UAV's CPU processes as many tasks as its clock speed allows.
5. Unprocessed tasks roll over to the next time slot, causing congestion.

## Expected Output in Graphs
Because Phase 1 is strictly the physical backend environment, it does not generate standalone performance graphs in the final paper. Instead, it generates the raw underlying numerical metrics (Delays, Throughputs, Queue Lengths, Energy Usage) that the AI in Phase 10 will plot. 
*   **Validation Output:** Terminal logs showing active task generation and queue congestion, proving the physics engine is functional.
