"""
Cache Manager
=============
Manages the cache state for an individual UAV.
"""

from typing import List, Dict, Optional
import time


class UAVCache:
    """Represents the service cache on a single UAV."""
    
    def __init__(self, uav_id: int, capacity_gb: float = 10.0):
        self.uav_id = uav_id
        self.capacity_gb = capacity_gb
        
        # Current cached services
        # dict: service_name -> { 'size': float, 'last_accessed': float, 'access_count': int }
        self.services: Dict[str, dict] = {}
        
    def get_used_capacity(self) -> float:
        """Returns currently used cache capacity in GB."""
        return sum(info['size'] for info in self.services.values())
        
    def get_utilization_ratio(self) -> float:
        """Returns cache utilization as a ratio 0.0 to 1.0."""
        return self.get_used_capacity() / self.capacity_gb
        
    def has_service(self, service_name: str) -> bool:
        """Checks if a service is currently in the cache."""
        return service_name in self.services
        
    def access_service(self, service_name: str):
        """Records an access to a cached service (for LRU/LFU tracking)."""
        if service_name in self.services:
            self.services[service_name]['last_accessed'] = time.time()
            self.services[service_name]['access_count'] += 1
            
    def add_service(self, service_name: str, size_gb: float) -> bool:
        """
        Attempts to add a service to the cache.
        Returns False if there is not enough capacity.
        """
        if service_name in self.services:
            return True # Already cached
            
        if self.get_used_capacity() + size_gb > self.capacity_gb:
            return False # Cache full
            
        self.services[service_name] = {
            'size': size_gb,
            'last_accessed': time.time(),
            'access_count': 0
        }
        return True
        
    def remove_service(self, service_name: str):
        """Removes a service from the cache."""
        if service_name in self.services:
            del self.services[service_name]
            
    def clear(self):
        """Clears the entire cache."""
        self.services.clear()
        
    def __repr__(self) -> str:
        return f"UAVCache_{self.uav_id}({self.get_used_capacity():.1f}/{self.capacity_gb:.1f} GB, {len(self.services)} svcs)"
