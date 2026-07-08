# baselines.py

def get_ablation_cases():
    """Returns the 5 ablation study cases defined by the user."""
    return {
        "Case 1 (No Twin)": {
            "caching_policy": "LRU", "migration_policy": "Reactive", 
            "deployment_policy": "Fixed", "scheduling_policy": "FCFS", "allocation_policy": "Equal"
        },
        "Case 2 (No Scenarios)": {
            "caching_policy": "Predictive", "migration_policy": "Predictive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        },
        "Case 3 (No Cache)": {
            "caching_policy": "None", "migration_policy": "Predictive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        },
        "Case 4 (No Migration)": {
            "caching_policy": "Predictive", "migration_policy": "Reactive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        },
        "Case 5 (Proposed Framework)": {
            "caching_policy": "Predictive", "migration_policy": "Predictive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        }
    }
    
def get_paper_baselines():
    return {
        "Reactive MEC": {
            "caching_policy": "LRU", "migration_policy": "Reactive", 
            "deployment_policy": "Fixed", "scheduling_policy": "FCFS", "allocation_policy": "Equal"
        },
        "LRU Cache": {
            "caching_policy": "LRU", "migration_policy": "Predictive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        },
        "Reactive Migration": {
            "caching_policy": "Predictive", "migration_policy": "Reactive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        },
        "Base Paper (HKPSO+MDDQN+STD3)": {
            "caching_policy": "LRU", "migration_policy": "Reactive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        },
        "Proposed (Generative Twin)": {
            "caching_policy": "Predictive", "migration_policy": "Predictive", 
            "deployment_policy": "HKPSO", "scheduling_policy": "MDDQN", "allocation_policy": "STD3"
        }
    }
