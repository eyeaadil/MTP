# baselines.py

def get_ablation_cases():
    """Returns the 5 ablation study cases defined by the user."""
    return {
        "Case 1 (No Twin)": {
            "twin": False, "pred_cache": False, "pred_migration": False, 
            "hkpso": False, "mddqn": False, "std3": False
        },
        "Case 2 (No Scenarios)": {
            "twin": True, "pred_cache": False, "pred_migration": True, 
            "hkpso": True, "mddqn": True, "std3": True
        },
        "Case 3 (No Cache)": {
            "twin": True, "pred_cache": False, "pred_migration": True, 
            "hkpso": True, "mddqn": True, "std3": True
        },
        "Case 4 (No Migration)": {
            "twin": True, "pred_cache": True, "pred_migration": False, 
            "hkpso": True, "mddqn": True, "std3": True
        },
        "Case 5 (Proposed Framework)": {
            "twin": True, "pred_cache": True, "pred_migration": True, 
            "hkpso": True, "mddqn": True, "std3": True
        }
    }
    
def get_paper_baselines():
    return {
        "Reactive MEC": {
            "twin": False, "pred_cache": False, "pred_migration": False, 
            "hkpso": False, "mddqn": False, "std3": False
        },
        "LRU Cache": {
            "twin": False, "pred_cache": False, "pred_migration": True, 
            "hkpso": True, "mddqn": True, "std3": True
        },
        "Reactive Migration": {
            "twin": True, "pred_cache": True, "pred_migration": False, 
            "hkpso": True, "mddqn": True, "std3": True
        },
        "Base Paper (HKPSO+MDDQN+STD3)": {
            "twin": False, "pred_cache": False, "pred_migration": False, 
            "hkpso": True, "mddqn": True, "std3": True
        },
        "Proposed (Generative Twin)": {
            "twin": True, "pred_cache": True, "pred_migration": True, 
            "hkpso": True, "mddqn": True, "std3": True
        }
    }
