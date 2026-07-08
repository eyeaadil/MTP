import os
import sys
import torch

# Ensure phase directories are in path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir)) # Root directory (UAV-MEC-DigitalTwin)
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, 'phase1_Physical UAV-MEC Simulator'))

from phase8_Predictive_Scheduling.models.mddqn import MDDQN
from phase9_Predictive_Resource_Allocation.resource_allocation.std3_actor import STD3Actor

class ModelsLoader:
    _mddqn = None
    _std3 = None
    
    @classmethod
    def get_mddqn(cls):
        if cls._mddqn is None:
            # MDDQN was trained on 50 users
            state_dim = (50 * 3) + 4 + 3 + 4 # 161
            model_path = os.path.join(parent_dir, 'phase8_Predictive_Scheduling', 'results', 'mddqn_model.pth')
            cls._mddqn = MDDQN(state_dim, num_users=50)
            if os.path.exists(model_path):
                cls._mddqn.load_state_dict(torch.load(model_path))
                cls._mddqn.eval()
            else:
                print(f"WARNING: Phase 8 MDDQN model not found at {model_path}. Using uninitialized weights.")
        return cls._mddqn
        
    @classmethod
    def get_std3(cls):
        if cls._std3 is None:
            # STD3 was trained on K=8 tasks
            state_dim = (8 * 3) + 4 + 4 + 3 # 35
            model_path = os.path.join(parent_dir, 'phase9_Predictive_Resource_Allocation', 'results', 'std3_actor.pth')
            cls._std3 = STD3Actor(state_dim, action_dim=8)
            if os.path.exists(model_path):
                cls._std3.load_state_dict(torch.load(model_path))
                cls._std3.eval()
            else:
                print(f"WARNING: Phase 9 STD3 model not found at {model_path}. Using uninitialized weights.")
        return cls._std3
