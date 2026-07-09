"""
Migration Cost
==============
Calculates the cost and delay associated with migrating a service.
"""

import math

# Simulated backhaul/mesh parameters
TRANSFER_RATE_MBPS = 2048.0  # 2 Gbps high-speed MEC backhaul

class MigrationCostModel:
    
    @staticmethod
    def calculate_transfer_delay(container_size_gb: float, transfer_rate_mbps: float = TRANSFER_RATE_MBPS) -> float:
        """
        Calculates the time (in seconds) required to transfer the service container.
        """
        # MEC LIVE MIGRATION: Transfer only the state delta (~10% of full container)
        effective_size_gb = container_size_gb * 0.10
        size_mb = effective_size_gb * 1024
        
        # Delay = Size(MB) / Rate(MBps)
        rate_MBps = transfer_rate_mbps / 8.0
        return size_mb / rate_MBps
        
    @staticmethod
    def is_migration_beneficial(cost_delay: float, expected_delay_reduction: float) -> bool:
        """
        Determines if the expected reduction in queuing/processing delay outweighs
        the temporary downtime caused by the migration transfer itself.
        """
        return expected_delay_reduction > cost_delay
