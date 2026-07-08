"""
Scenario Repository
===================
Stores generated scenarios attached to specific time slots.
"""

from typing import List, Dict, Optional
import json
from .scenario_generator import Scenario


class ScenarioRepository:
    """Stores and retrieves generated future scenarios."""
    
    def __init__(self):
        # time_slot -> list of scenarios
        self.scenarios_by_time: Dict[int, List[Scenario]] = {}
        
    def add_scenarios(self, time_slot: int, scenarios: List[Scenario]):
        self.scenarios_by_time[time_slot] = scenarios
        
    def get_scenarios(self, time_slot: int) -> List[Scenario]:
        return self.scenarios_by_time.get(time_slot, [])
        
    def get_most_probable_scenario(self, time_slot: int) -> Optional[Scenario]:
        scenarios = self.get_scenarios(time_slot)
        if not scenarios:
            return None
        return max(scenarios, key=lambda s: s.probability)
        
    def export_latest_json(self, file_path: str):
        if not self.scenarios_by_time:
            return
            
        latest_time = max(self.scenarios_by_time.keys())
        scenarios = self.scenarios_by_time[latest_time]
        
        data = [s.to_dict() for s in scenarios]
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=4)
