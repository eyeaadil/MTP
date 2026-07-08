import os
import torch
import numpy as np
import pandas as pd

from environment.scheduling_env import SchedulingEnv
from models.mddqn import MDDQN
from evaluation.baselines import Baselines
from evaluation.dashboard import EvalDashboard

def evaluate_method(env: SchedulingEnv, method: str, model: MDDQN = None, use_future: bool = True) -> dict:
    env.reset()
    state = env._get_state(use_future=use_future)
    rr_idx = 0
    info = {"success": 0, "failed": 0, "throughput": 0.0, "avg_delay": 0.0, "load": 0.0}
    
    total_load = 0.0
    
    for _ in range(env.max_time_slots):
        mask = env.get_action_mask()
        action = np.zeros(env.num_users)
        
        if method == "Random":
            action = Baselines.get_random_action(env, mask)
        elif method == "FCFS":
            action = Baselines.get_fcfs_action(env, mask)
        elif method == "RoundRobin":
            action, rr_idx = Baselines.get_round_robin_action(env, mask, rr_idx)
        elif method in ["Base_MDDQN", "Future_Aware_MDDQN"]:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
                
            with torch.no_grad():
                q_values = model(state_tensor).squeeze(0).numpy()
                q_values[mask == 0] = -1e9
                action = np.zeros(env.num_users)
                valid_count = int(np.sum(mask))
                num_to_select = min(env.o_max, valid_count)
                if num_to_select > 0:
                    selected = np.argsort(q_values)[-num_to_select:]
                    action[selected] = 1.0
                    
        next_state, reward, done, info = env.step(action)
        state = env._get_state(use_future=use_future)
        total_load += info["load"]
        
    total_tasks = info["success"] + info["failed"]
    success_rate = (info["success"] / total_tasks * 100.0) if total_tasks > 0 else 0.0
    failure_rate = (info["failed"] / total_tasks * 100.0) if total_tasks > 0 else 0.0
    avg_load = total_load / env.max_time_slots
    
    return {
        "Method": method,
        "Throughput": info["throughput"],
        "AvgDelay": info["avg_delay"],
        "SuccessRate": success_rate,
        "FailureRate": failure_rate,
        "AvgLoad": avg_load
    }

def evaluate():
    print("="*60)
    print("  PHASE 8 — SCHEDULING EVALUATION")
    print("="*60)
    
    env = SchedulingEnv(num_users=50, o_max=8)
    
    # Load trained model
    model_path = os.path.join(os.path.dirname(__file__), 'results', 'mddqn_model.pth')
    model = None
    if os.path.exists(model_path):
        model = MDDQN(env.state_dim, env.num_users)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        print("  Successfully loaded trained Future-Aware MDDQN model.\n")
    else:
        print(f"  WARNING: Model not found at {model_path}. Please run main_train.py first!")
        return
        
    methods = [
        "RoundRobin",
        "FCFS",
        "Random",
        "Base_MDDQN",
        "Future_Aware_MDDQN"
    ]
    
    results = []
    
    for method in methods:
        print(f"  Evaluating {method}...")
        np.random.seed(42) # Consistent evaluation scenarios
        
        use_future = True
        if method == "Base_MDDQN":
            use_future = False
            
        res = evaluate_method(env, method, model, use_future)
        results.append(res)
        
    # Save Results
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    df = pd.DataFrame(results)
    csv_path = os.path.join(results_dir, 'evaluation_metrics.csv')
    df.to_csv(csv_path, index=False)
    
    # Print summary
    print("\n  Evaluation Results:")
    print(df.to_string(index=False))
    
    # Dashboard
    dashboard_dir = os.path.join(results_dir, 'dashboard')
    dash = EvalDashboard(dashboard_dir)
    
    train_csv = os.path.join(results_dir, 'training_metrics.csv')
    dash.plot_training_metrics(train_csv)
    dash.plot_evaluation_comparison(df)
    
    print(f"\n  Metrics saved to {csv_path}")
    print(f"  Dashboard plots saved to {dashboard_dir}\n")
    print("="*60)
    print("  PHASE 8 EVALUATION COMPLETE")
    print("="*60)

if __name__ == "__main__":
    evaluate()
