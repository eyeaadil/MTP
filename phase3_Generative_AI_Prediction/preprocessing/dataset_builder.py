"""
Dataset Builder
===============
Extracts features from the Digital Twin State Repository and builds a
pandas DataFrame for Forecast Model training.

Features selected:
    - task_demand (total tasks)
    - avg_cpu_usage (mean across UAVs)
    - avg_bandwidth_usage (mean across UAVs)
    - avg_queue_length (mean across UAVs)
    - throughput
    - network_load
    - success_rate
    - service popularity (requests per service type)
"""

import pandas as pd
from typing import List


import numpy as np

def build_dataset(state_history: List) -> pd.DataFrame:
    """
    Build a training DataFrame from a list of TwinNetworkState objects.

    Args:
        state_history: List of TwinNetworkState snapshots.

    Returns:
        DataFrame with selected features for prediction.
    """
    if not state_history:
        return pd.DataFrame()

    records = []
    
    for state in state_history:
        # Use the exhaustive CSV flat serialization provided by the state
        row = state.to_csv_row()
        
        # We can explicitly remove any non-numeric or future_state keys if they sneak in,
        # but to_csv_row is guaranteed to be clean flat metrics.
        # Ensure we add total active users, etc., if needed, but they are in state.users
        row["total_users"] = float(len(state.users))
        row["active_users"] = float(sum(1 for u in state.users if getattr(u, 'active_tasks', 0) > 0))
        
        records.append(row)
        
    df = pd.DataFrame(records)
    df.set_index("timestamp", inplace=True)
    df = df.copy() # Prevent fragmentation warning
    
    # ── Aggregate Sparse Service Features ──
    req_cols = [c for c in df.columns if c.startswith("service_Service_") and c.endswith("_requests")]
    delay_cols = [c for c in df.columns if c.startswith("service_Service_") and c.endswith("_avg_delay")]
    
    if req_cols:
        # 1. Total service requests
        df["total_service_requests"] = df[req_cols].sum(axis=1)
        
        # 2. Service diversity (count of active services)
        df["active_services_count"] = (df[req_cols] > 0).sum(axis=1)
        
        # 3. Top-5 service request ratio
        # Sort each row to get top 5 requests sum
        top5_sum = np.sort(df[req_cols].values, axis=1)[:, -5:].sum(axis=1)
        df["top5_service_ratio"] = top5_sum / (df["total_service_requests"] + 1e-6)
        
        # 4. Service entropy
        p = df[req_cols].div(df["total_service_requests"] + 1e-6, axis=0)
        df["service_entropy"] = -(p * np.log(p + 1e-6)).sum(axis=1)
        
    if delay_cols:
        # 5. Average active service delay
        df["avg_service_delay"] = df[delay_cols].replace(0, np.nan).mean(axis=1).fillna(0.0)
        
    # Drop the hundreds of raw sparse features
    cols_to_drop = req_cols + delay_cols
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    
    return df
