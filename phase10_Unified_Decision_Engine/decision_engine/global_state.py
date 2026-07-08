from dataclasses import dataclass, field
from typing import Dict, List, Any, Tuple

@dataclass
class GlobalState:
    """Maintains the comprehensive state of the end-to-end framework."""
    time_slot: int = 0
    
    # Phase 2: Physical/Twin State
    uavs: List[Dict] = field(default_factory=list)
    users: List[Dict] = field(default_factory=list)
    
    # Phase 3: Informer Predictions
    future_demand: float = 0.0
    future_load: float = 0.0
    future_hotspots: List[Tuple[float, float]] = field(default_factory=list)
    
    # Phase 4: Scenarios
    scenarios: List[Dict] = field(default_factory=list)
    
    # Phase 5: Cache State
    cache_plan: Dict[int, List[str]] = field(default_factory=dict)
    
    # Phase 6: Migration State
    migration_plan: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    
    # Phase 7: Deployment State
    uav_positions: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    
    # Phase 8: Scheduling State
    scheduled_tasks: List[Dict] = field(default_factory=list)
    
    # Phase 9: Allocation State
    resource_allocation: Dict[str, float] = field(default_factory=dict)
