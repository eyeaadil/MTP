from dataclasses import dataclass, field
from typing import Dict, List, Any, Tuple

@dataclass
class GlobalState:
    """Maintains the comprehensive state of the end-to-end framework."""
    time_slot: int = 0
    
    # Just hold references to the active Phase 1 and Phase 2 managers
    physical_env: Any = None
    twin_repository: Any = None
    latest_scenarios: List[Any] = field(default_factory=list)

