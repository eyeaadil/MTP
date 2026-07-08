"""
Cooperative Cache
=================
Implements the lookup logic: Local UAV -> Neighbor UAVs -> Cloud.
"""

from typing import List, Tuple
import numpy as np
from .cache_manager import UAVCache
from models.uav import UAV  # type: ignore[import]

# Simulated communication delays (seconds)
DELAY_LOCAL_HIT = 0.01      # ~10ms processing
DELAY_NEIGHBOR_HIT = 0.05   # ~50ms UAV-UAV link
DELAY_CLOUD_MISS = 0.50     # ~500ms Backhaul fetch

class CooperativeCacheNetwork:
    """Manages cooperative lookup across all UAV caches."""
    
    def __init__(self, uav_caches: List[UAVCache]):
        self.caches = {cache.uav_id: cache for cache in uav_caches}
        
    def resolve_request(self, requesting_uav_id: int, service_name: str) -> Tuple[str, float]:
        """
        Resolves a service request.
        Returns: (ResultType, AddedDelay)
        ResultType is one of: "LocalHit", "NeighborHit", "CloudMiss"
        """
        # 1. Local Lookup
        local_cache = self.caches.get(requesting_uav_id)
        if local_cache and local_cache.has_service(service_name):
            local_cache.access_service(service_name)
            return "LocalHit", DELAY_LOCAL_HIT
            
        # 2. Neighbor Lookup
        # In a real system, we'd check distance. Here we assume all UAVs are connected via mesh.
        for uav_id, cache in self.caches.items():
            if uav_id != requesting_uav_id and cache.has_service(service_name):
                # Update neighbor's cache tracking
                cache.access_service(service_name)
                return "NeighborHit", DELAY_NEIGHBOR_HIT
                
        # 3. Cloud Miss (Fetch from cloud to local cache)
        # Note: In a reactive system, we would then add it to the local cache here (triggering replacement).
        # We will handle the cache insertion logic in the main simulation wrapper.
        return "CloudMiss", DELAY_CLOUD_MISS
