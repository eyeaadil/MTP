import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from experiments.experiment_runner import ExperimentRunner
from visualization.plotter import Plotter
from visualization.report_generator import ReportGenerator

def main():
    print("="*60)
    print("  PHASE 10 — UNIFIED DECISION ENGINE & END-TO-END EVAL")
    print("="*60)
    
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Run Experiments
    df_users = ExperimentRunner.run_experiment_1_users()
    df_uavs = ExperimentRunner.run_experiment_2_uavs()
    df_cache = ExperimentRunner.run_experiment_3_cache()
    df_ablation = ExperimentRunner.run_ablation_study()
    
    print("\n  All Experiments Completed! Generating Figures...")
    
    # 2. Visualize
    plotter = Plotter(results_dir)
    plotter.plot_experiment_1(df_users)
    plotter.plot_experiment_2(df_uavs)
    plotter.plot_experiment_3(df_cache)
    plotter.plot_ablation(df_ablation)
    plotter.plot_prediction_accuracy(df_users) # Re-use data for error plot
    
    # 3. Generate Reports
    reporter = ReportGenerator(results_dir)
    reporter.generate_statistical_summary(df_ablation)
    
    print("="*60)
    print("  PHASE 10 COMPLETE. Ready for Publication!")
    print("="*60)

if __name__ == "__main__":
    main()
