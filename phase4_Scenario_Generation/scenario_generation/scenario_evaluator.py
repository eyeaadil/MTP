"""
Scenario Evaluator
==================
Evaluates risk and severity of generated scenarios using a weighted
multi-factor score based on the worst-case values across the time horizon.
"""

from typing import List, Dict
import numpy as np
from .scenario_generator import Scenario


class ScenarioEvaluator:
    """Classifies risk levels of scenarios using weighted scoring."""
    
    def evaluate(self, scenarios: List[Scenario], predicted_state: dict) -> List[Dict]:
        """Returns evaluation dict per scenario."""
        evaluations = []
        current_users = predicted_state.get('total_users', 500)
        
        # Max normalization bounds for scoring (heuristic maximums for MEC)
        MAX_QUEUE = max(100.0, current_users * 0.1)  # Scales with network size
        MAX_DELAY = 1.0  # seconds
        MAX_CPU = 1.0
        MAX_DEMAND = max(100.0, current_users * 0.25)
        
        # Weights
        W_QUEUE = 0.35
        W_DELAY = 0.30
        W_CPU = 0.20
        W_DEMAND = 0.15
            
        for sc in scenarios:
            eval_dict = {
                "scenario_id": sc.scenario_id,
                "label": sc.label
            }
            
            # Use the max value over the 12-step horizon to evaluate risk
            q_max = max((max(v) if isinstance(v, list) and v else 0.0 for v in sc.queue_length.values()), default=0.0) if isinstance(sc.queue_length, dict) and sc.queue_length else max(sc.queue_length) if isinstance(sc.queue_length, list) and sc.queue_length else 0.0
            d_max = max(sc.avg_delay) if sc.avg_delay else 0.0
            c_max = max((max(v) if isinstance(v, list) and v else 0.0 for v in sc.cpu_usage.values()), default=0.0) if isinstance(sc.cpu_usage, dict) and sc.cpu_usage else max(sc.cpu_usage) if isinstance(sc.cpu_usage, list) and sc.cpu_usage else 0.0
            dem_max = max(sc.task_demand) if sc.task_demand else 0.0
            
            norm_q = min(1.0, q_max / MAX_QUEUE)
            norm_d = min(1.0, d_max / MAX_DELAY)
            norm_c = min(1.0, c_max / MAX_CPU)
            norm_dem = min(1.0, dem_max / MAX_DEMAND)
            
            risk_score = (W_QUEUE * norm_q) + (W_DELAY * norm_d) + (W_CPU * norm_c) + (W_DEMAND * norm_dem)
            
            eval_dict["risk_score"] = float(risk_score)
            
            if risk_score > 0.7:
                eval_dict["severity"] = "High Risk"
            elif risk_score > 0.4:
                eval_dict["severity"] = "Medium Risk"
            else:
                eval_dict["severity"] = "Low Risk"
                
            # Keep categorical for backward compatibility
            eval_dict["demand_risk"] = "High" if norm_dem > 0.7 else "Medium" if norm_dem > 0.4 else "Low"
            eval_dict["congestion_risk"] = "High" if (norm_q > 0.7 or norm_c > 0.8) else "Medium" if (norm_q > 0.4 or norm_c > 0.6) else "Low"
            
            evaluations.append(eval_dict)
            
        return evaluations
