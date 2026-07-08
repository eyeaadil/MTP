import sys
import os
import torch
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, 'phase1_Physical UAV-MEC Simulator'))

from simulator.environment import SimulationEnvironment
from phase8_Predictive_Scheduling.environment.scheduling_env import SchedulingEnv
from phase9_Predictive_Resource_Allocation.resource_allocation.allocation_env import AllocationEnv

from .global_state import GlobalState
from .metrics_manager import MetricsManager
from .models_loader import ModelsLoader

class UnifiedOrchestrator:
    def __init__(self, baseline_config: dict):
        self.state = GlobalState()
        self.metrics = MetricsManager()
        self.config = baseline_config
        
        num_users = baseline_config.get("num_users", 1000)
        num_uavs = baseline_config.get("num_uavs", 5)
        
        self.env = SimulationEnvironment(num_uavs=num_uavs, num_users=num_users)
        self.state.physical_env = self.env
        
        self.sched_policy = baseline_config.get("scheduling_policy", "FCFS")
        self.alloc_policy = baseline_config.get("allocation_policy", "Equal")
        
        self.mddqn = ModelsLoader.get_mddqn() if self.sched_policy == "MDDQN" else None
        self.std3 = ModelsLoader.get_std3() if self.alloc_policy == "STD3" else None
        
        self.twin_sync = None
        self.state_repo = None
        self.predictor = None
        self.scenario_gen = None
        
    def run_warmup(self, slots: int = 100):
        print(f"    Warming up physical environment for {slots} slots...")
        for _ in range(slots):
            self.env.step()
            
    def step(self):
        current_slot = self.env.current_time_slot
        
        # 1. Digital Twin Sync
        if self.twin_sync:
            twin_state = self.twin_sync.synchronize()
            
        scenarios = []
        # 2. Generative AI Prediction
        if self.state_repo and self.predictor and self.scenario_gen:
            if self.state_repo.get_size() >= 96:
                point_forecast = self.predictor.predict_next_state()
                scenarios = self.scenario_gen.generate_scenarios(point_forecast)
                
        self.state.latest_scenarios = scenarios
                
        # 3. Proactive Orchestration
        if current_slot % 10 == 0 and scenarios:
            pass # Deployment/Migration hooks go here
            
        # 4. Local AI Execution per UAV
        if self.sched_policy == "MDDQN" and self.mddqn:
            sched_env = SchedulingEnv(self.env, scenarios)
            state_dict = sched_env._get_state(use_future=(self.config.get("twin", True)))
            state_tensor = torch.FloatTensor(state_dict).unsqueeze(0)
            with torch.no_grad():
                action_logits = self.mddqn(state_tensor).squeeze(0).numpy()
                mask = sched_env.get_action_mask()
                action_logits[mask == 0] = -1e9
                selected_indices = np.argsort(action_logits)[-8:] # Select top 8
                
            selected_users = {self.env.users[i].user_id for i in selected_indices if i < len(self.env.users)}
            for uav in self.env.uavs:
                uav.apply_mddqn_mask(selected_users)
                
        if self.alloc_policy == "STD3" and self.std3:
            for uav in self.env.uavs:
                alloc_env = AllocationEnv(uav_reference=uav, scenarios=scenarios)
                state_dict = alloc_env._get_state(use_future=(self.config.get("twin", True)))
                state_tensor = torch.FloatTensor(state_dict).unsqueeze(0)
                with torch.no_grad():
                    action = self.std3(state_tensor).squeeze(0).numpy()
                uav.apply_std3_fractions(list(action))
                
        # 5. Advance Physical Simulator
        self.env.step()
        
        # 6. Extract genuine metrics from the physical burndown
        # The env processed tasks. Let's calculate slot metrics.
        # env.all_tasks and env.dropped_tasks are cumulative, so we track diff.
        
        if not hasattr(self, '_last_success_count'):
            self._last_success_count = 0
            self._last_fail_count = 0
            
        current_success = len(self.env.all_tasks)
        current_fail = len(self.env.dropped_tasks)
        
        slot_success = current_success - self._last_success_count
        slot_fail = current_fail - self._last_fail_count
        
        self._last_success_count = current_success
        self._last_fail_count = current_fail
        
        # Pull latest tasks to compute delay/throughput
        recent_tasks = self.env.all_tasks[-slot_success:] if slot_success > 0 else []
        throughput = sum([t.task_size for t in recent_tasks])
        delay = sum([t.total_delay for t in recent_tasks]) / max(1, slot_success)
        
        energy = sum([uav.slot_energy for uav in self.env.uavs])
        
        self.metrics.log_slot(
            delay=delay, throughput=throughput, chits=0, cmiss=0,
            success=slot_success, fail=slot_fail, energy=energy, load_std=0.0,
            m_succ=0, m_fail=0, pred_err=0.0
        )
        
    def run(self, max_slots: int = 50):
        for _ in range(max_slots):
            self.step()
        return self.metrics.get_summary()
