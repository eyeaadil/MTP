import re
import pandas as pd
import numpy as np


class FeatureEngineer:
    """
    Applies ML-specific feature engineering tailored for UAV-MEC environments.

    Design notes (Phase 3 performance work):
      * Interaction/domain features are built ONLY from columns that actually
        exist in the dataset. The previous version referenced aggregate names
        (``avg_bandwidth_usage``, ``avg_cpu_usage``, ``total_users``) that are
        never produced by ``to_csv_row`` / ``build_dataset`` or are constant, so
        almost every interaction silently evaporated. We now derive network-wide
        aggregates from the per-UAV columns first, then build interactions on
        those.
      * Physically-motivated features per target:
          - Queue:  ``net_queue_flow`` (arrivals − departures) directly drives
                    ΔQueue, which is what the residual model must learn.
          - Delay:  distance / congestion interactions (path loss ∝ distance²,
                    delay grows with queue/CPU load and falls with bandwidth).
          - Demand: daily fundamental + 2nd harmonic + event-cycle phase, matching
                    the phase-1 NHPP generator (daily sin period 240, event window
                    on a 1000-slot cycle).
    """
    TREND_PERIOD = 240.0        # daily NHPP trend period (phase1 environment.py)
    EVENT_PERIOD = 1000.0       # event-spike cycle (t % 1000 in (480, 520))
    EPS = 1e-6

    def __init__(
        self,
        lag_steps: list = [1, 2, 3, 6, 12, 24],
        rolling_windows: list = [5, 10, 20],
        base_columns: list = None,
        max_features: int = 115,
    ):
        self.lag_steps = lag_steps
        self.rolling_windows = rolling_windows
        self.base_columns = base_columns
        self.max_features = max_features

    def _resolve_base_columns(self, df: pd.DataFrame) -> list:
        if self.base_columns:
            return [c for c in self.base_columns if c in df.columns]
        return []

    @staticmethod
    def _matching(df: pd.DataFrame, prefix: str) -> list:
        """Per-UAV columns like ``cpu_usage_uav0`` for a given metric prefix."""
        pat = re.compile(rf'^{re.escape(prefix)}_uav\d+$')
        return [c for c in df.columns if pat.match(c)]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_eng = df.copy()
        base_cols = self._resolve_base_columns(df_eng)

        # 1. Rolling stats (mean/std/ema) on the forecast targets.
        for col in base_cols:
            for w in self.rolling_windows:
                df_eng[f'{col}_roll_mean_{w}'] = df_eng[col].rolling(window=w, min_periods=1).mean()
                df_eng[f'{col}_roll_std_{w}'] = df_eng[col].rolling(window=w, min_periods=1).std().fillna(0.0)
            df_eng[f'{col}_ema_10'] = df_eng[col].ewm(span=10, adjust=False).mean()

        # 2. Time features — daily fundamental + 2nd harmonic + event cycle.
        ts = None
        if 'timestamp' in df_eng.columns:
            ts = df_eng['timestamp'].astype(float)
        elif df_eng.index.name == 'timestamp':
            ts = pd.Series(df_eng.index.values, index=df_eng.index).astype(float)

        if ts is not None:
            df_eng['time_sin'] = np.sin(2 * np.pi * ts / self.TREND_PERIOD)
            df_eng['time_cos'] = np.cos(2 * np.pi * ts / self.TREND_PERIOD)
            # 2nd harmonic sharpens the daily shape the single sine can't capture.
            df_eng['time_sin2'] = np.sin(4 * np.pi * ts / self.TREND_PERIOD)
            df_eng['time_cos2'] = np.cos(4 * np.pi * ts / self.TREND_PERIOD)
            # Add even stronger cyclic features for demand pattern capture
            df_eng['time_sin4'] = np.sin(8 * np.pi * ts / self.TREND_PERIOD)
            df_eng['time_cos4'] = np.cos(8 * np.pi * ts / self.TREND_PERIOD)
            # Event-spike cycle phase (demand jumps on the 1000-slot window).
            df_eng['event_sin'] = np.sin(2 * np.pi * ts / self.EVENT_PERIOD)
            df_eng['event_cos'] = np.cos(2 * np.pi * ts / self.EVENT_PERIOD)
            df_eng['pseudo_hour'] = (ts // 3600) % 24
            df_eng['pseudo_minute'] = (ts // 60) % 60

        # 3. Lag features on the targets.
        for col in base_cols:
            for step in self.lag_steps:
                df_eng[f'{col}_lag_{step}'] = df_eng[col].shift(step).fillna(0.0)

        # 4. Network-wide aggregates derived from the per-UAV columns. These give
        #    the model a compact system-level view without the per-UAV explosion.
        cpu_cols = self._matching(df_eng, 'cpu_usage')
        bw_cols = self._matching(df_eng, 'bandwidth_usage')
        q_cols = self._matching(df_eng, 'queue_length')
        commq_cols = self._matching(df_eng, 'comm_queue_length')

        if cpu_cols:
            df_eng['net_cpu_mean'] = df_eng[cpu_cols].mean(axis=1)
            df_eng['net_cpu_max'] = df_eng[cpu_cols].max(axis=1)
        if bw_cols:
            df_eng['net_bw_mean'] = df_eng[bw_cols].mean(axis=1)
        if q_cols:
            df_eng['net_queue_total'] = df_eng[q_cols].sum(axis=1)
            df_eng['net_queue_mean'] = df_eng[q_cols].mean(axis=1)
            df_eng['net_queue_max'] = df_eng[q_cols].max(axis=1)
            df_eng['net_queue_imbalance'] = df_eng[q_cols].std(axis=1).fillna(0.0)
        if commq_cols:
            df_eng['net_comm_queue_total'] = df_eng[commq_cols].sum(axis=1)

        # 5. Flow / trend features.
        #    Queue change ≈ arrivals − departures → the residual (ΔQueue) target.
        if 'task_arrival_rate' in df_eng.columns and 'queue_departure_rate' in df_eng.columns:
            df_eng['net_queue_flow'] = df_eng['task_arrival_rate'] - df_eng['queue_departure_rate']
        if 'task_demand' in df_eng.columns and 'throughput' in df_eng.columns:
            df_eng['demand_minus_throughput'] = df_eng['task_demand'] - df_eng['throughput']

        if 'queue_length_uav0' in df_eng.columns:
            df_eng['queue_growth_rate'] = df_eng['queue_length_uav0'].diff().fillna(0.0)
        if 'task_demand' in df_eng.columns:
            df_eng['demand_trend'] = df_eng['task_demand'].diff().fillna(0.0)
        if 'avg_delay' in df_eng.columns:
            df_eng['delay_trend'] = df_eng['avg_delay'].diff().fillna(0.0)

        # 6. Physical / spatial drivers (now serialized by to_csv_row).
        #    Communication delay grows with user–UAV distance (path loss ∝ d²).
        if 'avg_user_uav_distance' in df_eng.columns:
            df_eng['dist_sq'] = df_eng['avg_user_uav_distance'] ** 2
            df_eng['dist_roll_mean_10'] = (
                df_eng['avg_user_uav_distance'].rolling(window=10, min_periods=1).mean()
            )
            if 'task_demand' in df_eng.columns:
                df_eng['dist_x_demand'] = df_eng['avg_user_uav_distance'] * df_eng['task_demand']

        # 7. Congestion / load interaction features (delay drivers).
        if 'net_queue_total' in df_eng.columns:
            # Queue occupancy
            df_eng['net_queue_occupancy'] = df_eng['net_queue_total'] / (df_eng['net_queue_total'].max() + 1e-6)
            
            if 'net_cpu_mean' in df_eng.columns:
                df_eng['queue_x_cpu'] = df_eng['net_queue_total'] * df_eng['net_cpu_mean']
            if 'net_bw_mean' in df_eng.columns:
                df_eng['queue_x_bw'] = df_eng['net_queue_total'] * df_eng['net_bw_mean']
                # High queue with low bandwidth ⇒ high delay.
                df_eng['congestion_ratio'] = df_eng['net_queue_total'] / (df_eng['net_bw_mean'] + self.EPS)
        if 'avg_delay' in df_eng.columns and 'queue_length_uav0' in df_eng.columns:
            df_eng['delay_x_queue'] = df_eng['avg_delay'] * df_eng['queue_length_uav0']

        # SINR Approximation & Available Bandwidth
        if 'avg_user_uav_distance' in df_eng.columns:
            # SINR ~ 1 / d^2
            df_eng['approx_sinr'] = 1.0 / (df_eng['avg_user_uav_distance']**2 + self.EPS)
            
        if 'net_bw_mean' in df_eng.columns:
            max_bw = df_eng['net_bw_mean'].max()
            df_eng['available_bandwidth'] = max_bw - df_eng['net_bw_mean']
            
        if 'net_cpu_mean' in df_eng.columns:
            df_eng['cpu_utilization_ratio'] = df_eng['net_cpu_mean'] / (df_eng['net_cpu_mean'].max() + self.EPS)
            
        if 'net_queue_total' in df_eng.columns and 'net_comm_queue_total' in df_eng.columns:
            df_eng['net_computation_queue_total'] = df_eng['net_queue_total'] - df_eng['net_comm_queue_total']
            
        # Hotspot Evolution
        if 'hotspot_density' in df_eng.columns:
            df_eng['hotspot_evolution'] = df_eng['hotspot_density'].diff().fillna(0.0)

        # Clean any inf/NaN produced by ratios/diffs before returning.
        df_eng = df_eng.replace([np.inf, -np.inf], 0.0)

        # Cap total feature count — trim oldest lag features first.
        drop_count = len(df_eng.columns) - self.max_features
        if drop_count > 0:
            lag_cols = [c for c in df_eng.columns if '_lag_' in c]
            cols_to_drop = lag_cols[-drop_count:] if len(lag_cols) >= drop_count else lag_cols
            df_eng = df_eng.drop(columns=cols_to_drop)

        return df_eng
