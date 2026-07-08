"""
Scenario Generator
==================
Defines the Scenario dataclass and orchestrates the generation of
multiple possible future scenarios from a single Informer prediction.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import uuid

@dataclass
class Scenario:
    """Represents a single possible future network state."""
    scenario_id: str
    probability: float          # 0.0 - 1.0
    task_demand: List[float] = field(default_factory=list)
    service_popularity: Dict[str, List[float]] = field(default_factory=dict)
    cpu_usage: List[float] = field(default_factory=list)
    bandwidth_usage: List[float] = field(default_factory=list)
    queue_length: List[float] = field(default_factory=list)
    avg_delay: List[float] = field(default_factory=list)
    uav_load: List[float] = field(default_factory=list)
    lower_bound: Dict[str, List[float]] = field(default_factory=dict) # 95% CI Lower
    upper_bound: Dict[str, List[float]] = field(default_factory=dict) # 95% CI Upper
    congestion_level: str = "Low"       # Low/Medium/High
    hotspot_location: Tuple[float, float] = (0.0, 0.0)
    label: str = "Normal"               # e.g., "Normal", "High Demand"
    explanation: List[str] = field(default_factory=list)      # XAI Reasons
    recommendations: List[str] = field(default_factory=list)  # Digital Twin Actions
    
    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "probability": round(self.probability, 4),
            "task_demand": [round(x, 2) for x in self.task_demand],
            "service_popularity": {k: [round(x, 2) for x in v] for k, v in self.service_popularity.items()},
            "cpu_usage": [round(x, 4) for x in self.cpu_usage],
            "bandwidth_usage": [round(x, 4) for x in self.bandwidth_usage],
            "queue_length": [round(x, 2) for x in self.queue_length],
            "avg_delay": [round(x, 4) for x in self.avg_delay],
            "uav_load": [round(x, 2) for x in self.uav_load],
            "congestion_level": self.congestion_level,
            "hotspot_location": (round(self.hotspot_location[0], 2), round(self.hotspot_location[1], 2)),
            "label": self.label,
            "explanation": self.explanation,
            "recommendations": self.recommendations
        }


class ScenarioGenerator:
    """Orchestrates scenario generation pipeline."""
    
    def __init__(self, monte_carlo_engine, scenario_builder):
        self.monte_carlo = monte_carlo_engine
        self.builder = scenario_builder
        
    def generate_scenarios(self, predicted_state: dict, num_samples: int = 100, users: list = None) -> Tuple[List[Scenario], List[Dict]]:
        """
        Takes the predicted future state and generates multiple scenarios.
        Returns a tuple of (scenarios, raw_samples).
        """
        # 1. Monte Carlo Sampling
        samples = self.monte_carlo.sample(predicted_state, num_samples)
        
        # 2. Cluster into K representative scenarios (handled by builder)
        scenarios = self.builder.build_scenarios(samples, predicted_state, users)
        
        return scenarios, samples
