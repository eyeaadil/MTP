import os
import sys

# Add the parent directory and physical simulator to path to ensure imports work
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(1, parent_dir)
sys.path.insert(2, os.path.join(parent_dir, 'phase1_Physical UAV-MEC Simulator'))

from main_train import train
from main_eval import evaluate

if __name__ == "__main__":
    results_dir = os.path.join(current_dir, 'results')
    model_path = os.path.join(results_dir, 'mddqn_model.pth')
    
    if not os.path.exists(model_path):
        print("Model not found. Starting training phase...")
        train()
    else:
        print(f"Found existing model at {model_path}. Skipping training.")
        
    print("\nStarting evaluation phase...")
    evaluate()
