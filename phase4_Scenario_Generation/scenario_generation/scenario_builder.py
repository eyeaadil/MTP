"""
Scenario Builder
================
Constructs the final Scenario objects by clustering Monte Carlo samples
using Gaussian Mixture Models (GMM) on multidimensional features.
Determines optimal K adaptively and infers geographic hotspots from Digital Twin spatial data.
Includes Explainable AI (XAI) and Decision Support Recommendation Generation.
"""

import uuid
import numpy as np
from typing import Dict, List, Tuple
from sklearn.mixture import GaussianMixture

from scipy.stats import gaussian_kde
from .scenario_generator import Scenario


class ScenarioBuilder:
    """Builds complete scenarios from multivariate samples."""
    
    def __init__(self, area_x: float = 1000.0, area_y: float = 1000.0, num_scenarios_range: Tuple[int, int] = (3, 6), classifier=None, clf_features=None):
        self.area_x = area_x
        self.area_y = area_y
        self.min_k, self.max_k = num_scenarios_range
        self.classifier = classifier
        self.clf_features = clf_features
        
    def build_scenarios(self, samples: List[Dict], predicted_state: Dict, users: List = None) -> List[Scenario]:
        """Cluster samples into K scenarios using GMM and build full objects."""
        
        # 1. Extract multidimensional feature vectors for clustering
        base_features = ["task_demand", "avg_delay", "avg_cpu_usage"]
        available_features = [f for f in samples[0].keys()]
        
        # Dynamically append all UAV queue lengths
        cluster_features = base_features + [f for f in available_features if f.startswith("queue_length_uav") or f.startswith("slot_cpu_uav")]
        
        # Ensure only available features are used
        cluster_features = [f for f in cluster_features if f in samples[0]]
        
        if not available_features:
            available_features = list(samples[0].keys())
            available_features = [f for f in available_features if isinstance(samples[0][f], list)]
            
        X = []
        for s in samples:
            vec = []
            for f in available_features:
                seq = s[f]
                if not seq:
                    vec.extend([0.0, 0.0, 0.0])
                    continue
                mean_val = np.mean(seq)
                max_val = np.max(seq)
                trend = seq[-1] - seq[0] if len(seq) > 1 else 0.0
                vec.extend([mean_val, max_val, trend])
            X.append(vec)
            
        X = np.array(X)
        
        # Calculate global means for XAI
        global_means = {}
        for key in samples[0].keys():
            if isinstance(samples[0][key], list):
                global_means[key] = np.mean([s[key][-1] for s in samples])
        
        # 2. Adaptive K Selection via BIC & GMM
        best_k = self.min_k
        best_labels = None
        best_score = float('inf')
        best_gmm = None
        
        max_k_actual = min(self.max_k, len(np.unique(X, axis=0)) - 1)
        
        if max_k_actual >= self.min_k:
            for k in range(self.min_k, max_k_actual + 1):
                gmm = GaussianMixture(n_components=k, random_state=42, covariance_type='full', n_init=3)
                labels = gmm.fit_predict(X)
                if len(np.unique(labels)) > 1:
                    score = gmm.bic(X)
                    if score < best_score:
                        best_score = score
                        best_k = k
                        best_labels = labels
                        best_gmm = gmm
        
        if best_labels is None:
            best_k = self.min_k
            best_gmm = GaussianMixture(n_components=best_k, random_state=42)
            best_labels = best_gmm.fit_predict(X)

        labels = best_labels
        centers = best_gmm.means_
        sorted_indices = np.argsort(centers[:, 0])
        
        scenarios = []
        cluster_counts = []
        
        for i, original_cluster_idx in enumerate(sorted_indices):
            cluster_mask = (labels == original_cluster_idx)
            cluster_samples = [samples[j] for j in range(len(samples)) if cluster_mask[j]]
            cluster_counts.append(len(cluster_samples))
            
            # Compute averages and confidence intervals (lower/upper bounds)
            avg_metrics = {}
            lower_bound = {}
            upper_bound = {}
            
            for key in samples[0].keys():
                if not isinstance(samples[0][key], list):
                    continue
                vals = np.array([s[key] for s in cluster_samples])
                mean_vals = vals.mean(axis=0)
                
                avg_metrics[key] = mean_vals.tolist()
                lower_bound[key] = np.maximum(0.0, np.percentile(vals, 2.5, axis=0)).tolist() # 95% Prediction Interval Lower
                upper_bound[key] = np.percentile(vals, 97.5, axis=0).tolist() # 95% Prediction Interval Upper
                
            service_pop = {}
            cpu_usage_dict = {}
            queue_length_dict = {}
            
            for key, val in avg_metrics.items():
                if key.startswith("service_") and key.endswith("_requests"):
                    svc_name = key.replace("service_", "").replace("_requests", "")
                    service_pop[svc_name] = val
                elif key.startswith("slot_cpu_uav"):
                    uav_id = key.replace("slot_cpu_", "")
                    cpu_usage_dict[uav_id] = val
                elif key.startswith("queue_length_uav"):
                    uav_id = key.replace("queue_length_", "")
                    queue_length_dict[uav_id] = val
                    
            if not cpu_usage_dict and "avg_cpu_usage" in avg_metrics:
                cpu_usage_dict["avg"] = avg_metrics["avg_cpu_usage"]
            if not queue_length_dict and "avg_queue_length" in avg_metrics:
                queue_length_dict["avg"] = avg_metrics["avg_queue_length"]
                    
            # AI Inference for Congestion
            congestion = self._infer_congestion(avg_metrics)
            
            # XAI Explanations & Recommendations
            explanation, recommendations = self._generate_xai_and_recommendations(avg_metrics, global_means, users, congestion)
            
            scenario_labels = ["Low Demand", "Normal", "High Demand", "Extreme", "Severe", "Critical"]
            label = scenario_labels[i] if i < len(scenario_labels) else f"Scenario {i}"
            
            hotspot = self._generate_hotspot(users)
            
            sc = Scenario(
                scenario_id=f"SCEN_{uuid.uuid4().hex[:6].upper()}",
                probability=0.0,
                task_demand=avg_metrics.get("task_demand", [0.0]),
                service_popularity=service_pop,
                cpu_usage=cpu_usage_dict,
                bandwidth_usage=avg_metrics.get("avg_bandwidth_usage", [0.0]),
                queue_length=queue_length_dict,
                avg_delay=avg_metrics.get("avg_delay", [0.0]),
                uav_load=avg_metrics.get("network_load", [0.0]),
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                congestion_level=congestion,
                hotspot_location=hotspot,
                label=label,
                explanation=explanation,
                recommendations=recommendations
            )
            scenarios.append(sc)
            
        total_samples = len(samples)
        for i, sc in enumerate(scenarios):
            sc.probability = cluster_counts[i] / total_samples
            
        return scenarios
        
    def _infer_congestion(self, avg_metrics: Dict) -> str:
        """Use trained ML classifier if available, else fallback to rules."""
        if self.classifier is not None and self.clf_features is not None:
            # Build feature vector
            vec = []
            for f in self.clf_features:
                if f in avg_metrics:
                    vec.append(avg_metrics[f][-1])
                else:
                    vec.append(0.0)
            
            try:
                import pandas as pd
                X_df = pd.DataFrame([vec], columns=self.clf_features)
                pred = self.classifier.predict(X_df)[0]
                if pred == 2: return "High"
                elif pred == 1: return "Medium"
                else: return "Low"
            except Exception as e:
                pass
                
        # Fallback
        cpu = avg_metrics.get("avg_cpu_usage", [0.0])[-1]
        queue = avg_metrics.get("queue_length_uav0", avg_metrics.get("queue_length", [0.0]))[-1]
        if cpu > 0.85 or queue > 30: return "High"
        elif cpu > 0.6 or queue > 15: return "Medium"
        return "Low"
        
    def _generate_xai_and_recommendations(self, avg_metrics: Dict, global_means: Dict, users: List, congestion: str) -> Tuple[List[str], List[str]]:
        """Generate Natural Language Explanations and Digital Twin Recommendations."""
        explanations = []
        recs = []
        
        dem_final = avg_metrics.get("task_demand", [0.0])[-1]
        dem_global = global_means.get("task_demand", 0.1)
        if dem_global == 0: dem_global = 0.1
        
        dem_ratio = dem_final / dem_global
        if dem_ratio > 1.2:
            explanations.append(f"Task demand spiked by {((dem_ratio-1)*100):.0f}% above baseline.")
            recs.append("Proactively power on standby MEC servers to handle incoming traffic spike.")
        elif dem_ratio < 0.8:
            explanations.append(f"Task demand dropped by {((1-dem_ratio)*100):.0f}% below baseline.")
            recs.append("Power down redundant UAVs to conserve battery life.")
            
        q_final = avg_metrics.get("queue_length_uav0", avg_metrics.get("queue_length", [0.0]))[-1]
        if q_final > 40:
            explanations.append(f"Processing queues reached critical levels ({q_final:.0f} tasks).")
            recs.append("Offload 25% of queued tasks to neighboring MEC nodes.")
            
        cpu_final = avg_metrics.get("avg_cpu_usage", [0.0])[-1]
        if cpu_final > 0.85:
            explanations.append(f"CPU utilization saturated at {cpu_final*100:.1f}%.")
            recs.append("Reallocate bandwidth from background services to critical computing tasks.")
            
        if congestion == "High":
            explanations.append("AI Classified scenario as High Congestion.")
            recs.append("Activate Aggressive Offloading policy.")
            
        if not explanations:
            explanations.append("Network operating within normal expected variance.")
            recs.append("Maintain current operational parameters.")
            
        return explanations, recs
            
    def _generate_hotspot(self, users: List) -> Tuple[float, float]:
        if not users or len(users) < 5:
            x = np.random.uniform(100, self.area_x - 100)
            y = np.random.uniform(100, self.area_y - 100)
            return (x, y)
            
        coords = np.array([(u.x, u.y) for u in users])
        try:
            kde = gaussian_kde(coords.T)
            x_grid = np.linspace(0, self.area_x, 20)
            y_grid = np.linspace(0, self.area_y, 20)
            X_mesh, Y_mesh = np.meshgrid(x_grid, y_grid)
            positions = np.vstack([X_mesh.ravel(), Y_mesh.ravel()])
            
            density = kde(positions)
            max_idx = np.argmax(density)
            return float(positions[0, max_idx]), float(positions[1, max_idx])
        except np.linalg.LinAlgError:
            return float(coords[0, 0]), float(coords[0, 1])
