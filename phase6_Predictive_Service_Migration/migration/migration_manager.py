"""
Migration Manager
=================
Defines a Service Instance and the Global Service Registry which tracks
where services are currently executing.
"""

from typing import Dict, Optional
from dataclasses import dataclass

@dataclass
class ServiceInstance:
    """Represents a running service on a UAV."""
    service_name: str
    host_uav: int
    container_size_gb: float
    cpu_usage_mips: float = 0.0
    memory_usage_mb: float = 0.0
    active_users: int = 0
    is_stateful: bool = True
    last_migrated_slot: int = -999  # <--- UPGRADE 1: Add Cooldown Tracker


class ServiceRegistry:
    """Tracks the physical location of services across the UAV network."""
    
    def __init__(self):
        # service_name -> ServiceInstance
        self.services: Dict[str, ServiceInstance] = {}
        
    def register_service(self, service: ServiceInstance):
        """Registers a service or updates its location."""
        self.services[service.service_name] = service
        
    def get_service_location(self, service_name: str) -> Optional[int]:
        """Returns the UAV ID hosting the service."""
        if service_name in self.services:
            return self.services[service_name].host_uav
        return None
        
    def move_service(self, service_name: str, target_uav: int, current_time: int = 0):
        """Moves a service to a new UAV and logs the time."""
        if service_name in self.services:
            self.services[service_name].host_uav = target_uav
            self.services[service_name].last_migrated_slot = current_time
            
    def get_services_on_uav(self, uav_id: int) -> Dict[str, ServiceInstance]:
        """Returns all services currently hosted on a specific UAV."""
        return {name: svc for name, svc in self.services.items() if svc.host_uav == uav_id}
        
    def __repr__(self) -> str:
        s = "Service Registry:\n"
        for name, svc in self.services.items():
            s += f"  - {name}: UAV_{svc.host_uav}\n"
        return s
