"""
Migration Repository
====================
Stores migration history and decisions.
"""

from typing import Dict, List, Tuple

class MigrationRepository:
    
    def __init__(self):
        # time_slot -> list of (service_name, from_uav, to_uav, cost_delay)
        self.history: Dict[int, List[Tuple[str, int, int, float]]] = {}
        self.total_migrations = 0
        self.total_migration_cost_gb = 0.0
        
    def record_migration(self, time_slot: int, service_name: str, from_uav: int, to_uav: int, size_gb: float):
        if time_slot not in self.history:
            self.history[time_slot] = []
            
        self.history[time_slot].append((service_name, from_uav, to_uav, size_gb))
        self.total_migrations += 1
        self.total_migration_cost_gb += size_gb
        
    def get_summary(self) -> dict:
        return {
            "total_migrations": self.total_migrations,
            "total_migration_cost_gb": self.total_migration_cost_gb
        }
