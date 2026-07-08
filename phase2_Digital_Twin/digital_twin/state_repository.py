"""
State Repository
================
Historical storage for Digital Twin network state snapshots.

Every simulation time slot, a TwinNetworkState is appended.
This creates the dataset for Informer training in Phase 3.
"""

import os
import json
import csv
from typing import List, Optional
from collections import deque

from digital_twin.twin_state import TwinNetworkState


class StateRepository:
    """Stores chronological TwinNetworkState snapshots."""

    def __init__(self, max_history: int = 1000):
        # Automatically drops the oldest states when full
        self.state_history = deque(maxlen=max_history)

    def add_state(self, state: TwinNetworkState) -> None:
        self.state_history.append(state)

    def get_size(self) -> int:
        return len(self.state_history)

    # ── Query Functions (Step 14) ────────────────────────────────────────

    def get_latest_state(self) -> Optional[TwinNetworkState]:
        if not self.state_history:
            return None
        return self.state_history[-1]

    def get_state_at(self, timestamp: int) -> Optional[TwinNetworkState]:
        for state in self.state_history:
            if state.timestamp == timestamp:
                return state
        return None

    def get_uav_state(self, uav_id: int, timestamp: Optional[int] = None) -> Optional[dict]:
        state = (self.get_state_at(timestamp) if timestamp is not None
                 else self.get_latest_state())
        if state is None:
            return None
        for uav in state.uavs:
            if uav.uav_id == uav_id:
                return uav.to_dict()
        return None

    def get_service_state(self, service_name: str, timestamp: Optional[int] = None) -> Optional[dict]:
        state = (self.get_state_at(timestamp) if timestamp is not None
                 else self.get_latest_state())
        if state is None:
            return None
        svc = state.services.get(service_name)
        return svc.to_dict() if svc else None

    def get_network_load(self) -> float:
        state = self.get_latest_state()
        return state.network_load if state else 0.0

    def get_history_range(self, start: int, end: int) -> List[TwinNetworkState]:
        return [s for s in self.state_history if start <= s.timestamp <= end]

    def get_all_states(self) -> List[TwinNetworkState]:
        return list(self.state_history)

    # ── Export: CSV (Step 13) ────────────────────────────────────────────

    def export_csv(self, path: str) -> str:
        if not self.state_history:
            return path
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        rows = [state.to_csv_row() for state in self.state_history]
        all_columns = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    all_columns.append(key)
                    seen.add(key)
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    # ── Export: JSON ─────────────────────────────────────────────────────

    def export_json(self, path: str) -> str:
        if not self.state_history:
            return path
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        data = {
            "total_states": len(self.state_history),
            "states": [state.to_dict() for state in self.state_history],
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        return path

    def __repr__(self) -> str:
        return f"StateRepository(states={len(self.state_history)})"
