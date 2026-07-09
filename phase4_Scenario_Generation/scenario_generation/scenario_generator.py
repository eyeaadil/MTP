"""
Scenario Generator
==================
Defines the Scenario dataclass and orchestrates the generation of
multiple possible future scenarios from a single Informer prediction.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import uuid
import numpy as np

@dataclass
class Scenario:
    """Represents a single possible future network state."""
    scenario_id: str
    probability: float          # 0.0 - 1.0
    task_demand: List[float] = field(default_factory=list)
    service_popularity: Dict[str, List[float]] = field(default_factory=dict)
    cpu_usage: Dict[str, List[float]] = field(default_factory=dict)
    bandwidth_usage: List[float] = field(default_factory=list)
    queue_length: Dict[str, List[float]] = field(default_factory=dict)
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
            "cpu_usage": {k: [round(x, 4) for x in v] for k, v in self.cpu_usage.items()} if isinstance(self.cpu_usage, dict) else [round(x, 4) for x in self.cpu_usage],
            "bandwidth_usage": [round(x, 4) for x in self.bandwidth_usage],
            "queue_length": {k: [round(x, 2) for x in v] for k, v in self.queue_length.items()} if isinstance(self.queue_length, dict) else [round(x, 2) for x in self.queue_length],
            "avg_delay": [round(x, 4) for x in self.avg_delay],
            "uav_load": [round(x, 2) for x in self.uav_load],
            "congestion_level": self.congestion_level,
            "hotspot_location": (round(self.hotspot_location[0], 2), round(self.hotspot_location[1], 2)),
            "label": self.label,
            "explanation": self.explanation,
            "recommendations": self.recommendations
        }


class ScenarioGenerator:
    """Orchestrates scenario generation pipeline using Conditional VAE."""
    
    def __init__(self, vae_engine, scenario_builder):
        self.vae_engine = vae_engine
        self.builder = scenario_builder
        
    def generate_scenarios(self, current_state: dict, predicted_state: dict, num_samples: int = 100, users: list = None) -> Tuple[List[Scenario], List[Dict]]:
        """
        Takes the current state and predicted future state, generates multiple VAE scenarios,
        re-centers them on the baseline prediction, and clusters them.
        Returns a tuple of (scenarios, raw_samples).
        """
        # 1. VAE Sampling (Conditional generation based on current state)
        trajectories, latent_z = self.vae_engine.generate(current_state, num_samples)
        
        # 2. Re-center the ensemble on the TimeMixer point forecast
        for i, feat in enumerate(self.vae_engine.feature_names):
            if feat in predicted_state and isinstance(predicted_state[feat], list):
                baseline = np.array(predicted_state[feat])
                ensemble_mean = trajectories[:, :, i].mean(axis=0)
                
                if "cpu" in feat or "success" in feat or "bandwidth" in feat:
                    # Multiplicative shift for bounded variables to prevent harsh clipping
                    scale_factor = (baseline + 1e-6) / (ensemble_mean + 1e-6)
                    trajectories[:, :, i] *= scale_factor[None, :]
                    trajectories[:, :, i] = np.clip(trajectories[:, :, i], 0.0, 1.0)
                else:
                    # Additive shift for unbounded variables (Tasks, Queue lengths)
                    trajectories[:, :, i] += (baseline - ensemble_mean)[None, :]
                    trajectories[:, :, i] = np.maximum(trajectories[:, :, i], 0.0)

        samples = self.vae_engine.to_sample_dicts(trajectories)
        
        # Fill VAE-only features into the predicted state (for export/reference)
        for i, feat in enumerate(self.vae_engine.feature_names):
            if feat not in predicted_state:
                predicted_state[feat] = trajectories[:, :, i].mean(axis=0).tolist()
        predicted_state["network_load"] = predicted_state.get("avg_bandwidth_usage", [0.0] * self.vae_engine.horizon)
        for s in samples:
            s["network_load"] = list(s.get("avg_bandwidth_usage", [0.0] * self.vae_engine.horizon))
        
        # 3. Cluster into K representative scenarios (handled by builder)
        scenarios = self.builder.build_scenarios(samples, predicted_state, users, latent_z=latent_z)
        
        return scenarios, samples
