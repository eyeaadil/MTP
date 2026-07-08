"""
Cache Repository
================
Stores hit/miss tracking over the simulation.
"""

from typing import Dict, List


class CacheRepository:
    def __init__(self):
        # time_slot -> {"hits": int, "coop_hits": int, "misses": int, "backhaul_gb": float}
        self.history: Dict[int, dict] = {}
        
        self.total_requests = 0
        self.local_hits = 0
        self.neighbor_hits = 0
        self.cloud_misses = 0
        self.total_backhaul_gb = 0.0
        
    def record_result(self, time_slot: int, result: str, service_size_gb: float):
        self.total_requests += 1
        
        if time_slot not in self.history:
            self.history[time_slot] = {"local_hits": 0, "neighbor_hits": 0, "misses": 0, "backhaul_gb": 0.0}
            
        if result == "LocalHit":
            self.local_hits += 1
            self.history[time_slot]["local_hits"] += 1
        elif result == "NeighborHit":
            self.neighbor_hits += 1
            self.history[time_slot]["neighbor_hits"] += 1
        elif result == "CloudMiss":
            self.cloud_misses += 1
            self.total_backhaul_gb += service_size_gb
            self.history[time_slot]["misses"] += 1
            self.history[time_slot]["backhaul_gb"] += service_size_gb
            
    def get_summary(self) -> dict:
        if self.total_requests == 0:
            return {}
            
        return {
            "total_requests": self.total_requests,
            "local_hit_ratio": self.local_hits / self.total_requests,
            "neighbor_hit_ratio": self.neighbor_hits / self.total_requests,
            "total_hit_ratio": (self.local_hits + self.neighbor_hits) / self.total_requests,
            "cloud_miss_ratio": self.cloud_misses / self.total_requests,
            "total_backhaul_gb": self.total_backhaul_gb
        }
