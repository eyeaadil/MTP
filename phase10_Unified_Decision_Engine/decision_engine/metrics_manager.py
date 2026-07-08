import numpy as np

class MetricsManager:
    """Collects and processes the end-to-end metrics."""
    def __init__(self):
        self.metrics = {
            "delay": [],
            "throughput": [],
            "cache_hits": 0,
            "cache_misses": 0,
            "success": 0,
            "failed": 0,
            "energy": [],
            "loads": [],
            "migration_success": 0,
            "migration_failed": 0,
            "pred_error": []
        }
        
    def reset(self):
        self.metrics = {
            "delay": [],
            "throughput": [],
            "cache_hits": 0,
            "cache_misses": 0,
            "success": 0,
            "failed": 0,
            "energy": [],
            "loads": [],
            "migration_success": 0,
            "migration_failed": 0,
            "pred_error": []
        }
        
    def log_slot(self, delay, throughput, chits, cmiss, success, fail, energy, load_std, m_succ, m_fail, pred_err):
        self.metrics["delay"].append(delay)
        self.metrics["throughput"].append(throughput)
        self.metrics["cache_hits"] += chits
        self.metrics["cache_misses"] += cmiss
        self.metrics["success"] += success
        self.metrics["failed"] += fail
        self.metrics["energy"].append(energy)
        self.metrics["loads"].append(load_std) # Load Balance Index proxy
        self.metrics["migration_success"] += m_succ
        self.metrics["migration_failed"] += m_fail
        self.metrics["pred_error"].append(pred_err)
        
    def get_summary(self):
        total_tasks = max(1, self.metrics["success"] + self.metrics["failed"])
        total_cache = max(1, self.metrics["cache_hits"] + self.metrics["cache_misses"])
        total_migr = max(1, self.metrics["migration_success"] + self.metrics["migration_failed"])
        
        return {
            "AvgDelay": np.mean(self.metrics["delay"]) if self.metrics["delay"] else 0.0,
            "Throughput": np.sum(self.metrics["throughput"]),
            "CacheHitRatio": (self.metrics["cache_hits"] / total_cache) * 100.0,
            "SuccessRate": (self.metrics["success"] / total_tasks) * 100.0,
            "FailureRate": (self.metrics["failed"] / total_tasks) * 100.0,
            "TotalEnergy": np.sum(self.metrics["energy"]),
            "LoadBalance": np.mean(self.metrics["loads"]) if self.metrics["loads"] else 0.0, # Lower is better
            "MigrationSuccess": (self.metrics["migration_success"] / total_migr) * 100.0 if total_migr > 0 else 100.0,
            "PredError": np.mean(self.metrics["pred_error"]) if self.metrics["pred_error"] else 0.0
        }
