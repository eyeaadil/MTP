import os
import torch
import numpy as np
import pandas as pd

from resource_allocation.allocation_env import AllocationEnv
from resource_allocation.std3_actor import STD3Actor
from resource_allocation.allocation_baselines import AllocationBaselines
from resource_allocation.allocation_dashboard import AllocationDashboard

def evaluate_method(env: AllocationEnv, method: str, model: STD3Actor = None, use_future: bool = True) -> tuple:
    env.reset()
    state = env._get_state(use_future=use_future)
    allocation_history = []
    
    for _ in range(env.max_time_slots):
        if method == "Equal":
            action = AllocationBaselines.get_equal_allocation(env.k_max)
        elif method == "Random":
            action = AllocationBaselines.get_random_allocation(env.k_max)
        elif method in ["Base_STD3", "Future_Aware_STD3"]:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action = model(state_tensor).squeeze(0).numpy()
                
        allocation_history.append(action)
        next_state, reward, done, info = env.step(action)
        state = env._get_state(use_future=use_future)
        
    total_tasks = info["success"] + info["failed"]
    success_rate = (info["success"] / total_tasks * 100.0) if total_tasks > 0 else 0.0
    failure_rate = (info["failed"] / total_tasks * 100.0) if total_tasks > 0 else 0.0
    
    results = {
        "Method": method,
        "Throughput": info["throughput"],
        "AvgDelay": info["avg_delay"],
        "SuccessRate": success_rate,
        "FailureRate": failure_rate,
        "CPU_Util": info["cpu_utilization"]
    }
        
    return results, allocation_history

def evaluate():
    print("="*60)
    print("  PHASE 9 — RESOURCE ALLOCATION EVALUATION")
    print("="*60)
    
    env = AllocationEnv(k_max=8)
    
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    model_path = os.path.join(results_dir, 'std3_actor.pth')
    
    model = None
    if os.path.exists(model_path):
        model = STD3Actor(env.state_dim, env.action_dim)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        print("  Successfully loaded trained Future-Aware STD3 model.\n")
    else:
        print(f"  WARNING: Model not found at {model_path}. Please run main_train.py first!")
        return
        
    methods = [
        "Equal",
        "Random",
        "Base_STD3",
        "Future_Aware_STD3"
    ]
    
    results = []
    dash = AllocationDashboard(os.path.join(results_dir, 'dashboard'))
    
    for method in methods:
        print(f"  Evaluating {method}...")
        np.random.seed(42) # Consistent evaluation scenarios
        
        use_future = True
        if method == "Base_STD3":
            use_future = False
            
        res, history = evaluate_method(env, method, model, use_future)
        results.append(res)
        
        # Plot distribution for this method
        dash.plot_allocation_distribution(history, method)
        
    # Save Results
    df = pd.DataFrame(results)
    csv_path = os.path.join(results_dir, 'evaluation_metrics.csv')
    df.to_csv(csv_path, index=False)
    
    # Print summary
    print("\n  Evaluation Results:")
    print(df.to_string(index=False))
    
    # Dashboard
    train_csv = os.path.join(results_dir, 'training_metrics.csv')
    dash.plot_training_metrics(train_csv)
    dash.plot_evaluation_comparison(df)
    
    print(f"\n  Metrics saved to {csv_path}")
    print(f"  Dashboard plots saved to {dash.output_dir}\n")
    print("="*60)
    print("  PHASE 9 EVALUATION COMPLETE")
    print("="*60)

if __name__ == "__main__":
    evaluate()
