import pandas as pd
from decision_engine.orchestration import UnifiedOrchestrator
from .baselines import get_paper_baselines, get_ablation_cases

class ExperimentRunner:
    """Runs all the massive scaled experiments required for the final paper."""
    
    @staticmethod
    def run_experiment_1_users():
        """Vary Number of Users [1000, 2000, 3000, 4000, 5000]"""
        print("  Running Exp 1: Varying Users...")
        results = []
        user_counts = list(range(1000, 5001, 200)) # 1000 to 5000 with gap of 200
        baselines = get_paper_baselines()
        
        for num_users in user_counts:
            for name, config in baselines.items():
                cfg = config.copy()
                cfg["num_users"] = num_users
                
                orch = UnifiedOrchestrator(cfg)
                orch.run_warmup(slots=100)
                orch.metrics.reset()
                summary = orch.run(max_slots=100) # Fast forward 100 slots
                summary["Method"] = name
                summary["NumUsers"] = num_users
                results.append(summary)
                
        return pd.DataFrame(results)

    @staticmethod
    def run_experiment_2_uavs():
        """Vary Number of UAVs [5, 10, 15, 20]"""
        print("  Running Exp 2: Varying UAVs...")
        results = []
        uav_counts = list(range(5, 21, 2)) # 5, 7, 9... 19
        baselines = get_paper_baselines()
        
        for num_uavs in uav_counts:
            for name, config in baselines.items():
                cfg = config.copy()
                cfg["num_uavs"] = num_uavs
                
                orch = UnifiedOrchestrator(cfg)
                orch.run_warmup(slots=100)
                orch.metrics.reset()
                summary = orch.run(max_slots=100)
                summary["Method"] = name
                summary["NumUAVs"] = num_uavs
                results.append(summary)
                
        return pd.DataFrame(results)

    @staticmethod
    def run_experiment_3_cache():
        """Vary Cache Capacity [2, 5, 10, 20]"""
        print("  Running Exp 3: Varying Cache...")
        results = []
        cache_sizes = list(range(2, 21, 2)) # 2, 4, 6... 20
        baselines = get_paper_baselines()
        
        for size in cache_sizes:
            for name, config in baselines.items():
                cfg = config.copy()
                cfg["cache_size"] = size
                
                orch = UnifiedOrchestrator(cfg)
                orch.run_warmup(slots=100)
                orch.metrics.reset()
                summary = orch.run(max_slots=100)
                summary["Method"] = name
                summary["CacheSize"] = size
                results.append(summary)
                
        return pd.DataFrame(results)

    @staticmethod
    def run_ablation_study():
        print("  Running Ablation Study...")
        results = []
        cases = get_ablation_cases()
        
        for name, config in cases.items():
            orch = UnifiedOrchestrator(config)
            orch.run_warmup(slots=100)
            orch.metrics.reset()
            summary = orch.run(max_slots=500) # Run longer for stable ablation stats
            summary["Method"] = name
            results.append(summary)
            
        return pd.DataFrame(results)
