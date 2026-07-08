"""
Scenario Metrics
================
Calculates diversity, coverage, and confidence of the scenario set.
"""

from typing import List, Dict
import numpy as np
from .scenario_generator import Scenario


class ScenarioMetrics:
    
    @staticmethod
    def compute_metrics(scenarios: List[Scenario]) -> Dict[str, float]:
        if not scenarios:
            return {}
            
        # 1. Diversity (Average pairwise distance of maximum demand)
        demands = [max(s.task_demand) if s.task_demand else 0.0 for s in scenarios]
        if len(demands) > 1:
            diffs = []
            for i in range(len(demands)):
                for j in range(i+1, len(demands)):
                    diffs.append(abs(demands[i] - demands[j]))
            diversity = float(np.mean(diffs))
        else:
            diversity = 0.0
            
        # 2. Coverage (Range of demand covered)
        coverage = max(demands) - min(demands) if demands else 0.0
        
        # 3. Confidence (Entropy of probability distribution)
        # Lower entropy = higher confidence in one scenario
        probs = [s.probability for s in scenarios if s.probability > 0]
        entropy = -sum(p * np.log2(p) for p in probs)
        
        # Max entropy for N scenarios is log2(N)
        max_entropy = np.log2(len(scenarios)) if len(scenarios) > 1 else 1.0
        confidence = max(0.0, 1.0 - (entropy / max_entropy)) if max_entropy > 0 else 1.0
        
        return {
            "diversity": round(diversity, 2),
            "coverage": round(coverage, 2),
            "confidence": round(confidence, 4),
            "entropy": round(entropy, 4)
        }
