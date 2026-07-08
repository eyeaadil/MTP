import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

class Plotter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        # Use seaborn style for professional publication look
        sns.set_theme(style="whitegrid")
        
    def plot_experiment_1(self, df: pd.DataFrame):
        """Vary Users -> Delay, Throughput, Success Rate"""
        metrics = [("AvgDelay", "Average Delay (s)", "fig3_delay.png"),
                   ("Throughput", "System Throughput (MB)", "fig4_throughput.png"),
                   ("SuccessRate", "Task Success Rate (%)", "fig7_success_rate.png")]
                   
        for col, ylabel, filename in metrics:
            plt.figure(figsize=(8, 6))
            sns.lineplot(data=df, x="NumUsers", y=col, hue="Method", marker='o', linewidth=2)
            plt.title(f"{ylabel} vs Number of Users")
            plt.xlabel("Number of Users")
            plt.ylabel(ylabel)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
            plt.close()
            
    def plot_experiment_2(self, df: pd.DataFrame):
        """Vary UAVs -> Energy"""
        plt.figure(figsize=(8, 6))
        sns.lineplot(data=df, x="NumUAVs", y="TotalEnergy", hue="Method", marker='s', linewidth=2)
        plt.title("Energy Consumption vs Number of UAVs")
        plt.xlabel("Number of UAVs")
        plt.ylabel("Energy (Joules)")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig6_energy.png"), dpi=300)
        plt.close()
        
    def plot_experiment_3(self, df: pd.DataFrame):
        """Vary Cache -> Cache Hit Ratio"""
        plt.figure(figsize=(8, 6))
        sns.lineplot(data=df, x="CacheSize", y="CacheHitRatio", hue="Method", marker='^', linewidth=2)
        plt.title("Cache Hit Ratio vs Cache Capacity")
        plt.xlabel("Cache Capacity (GB)")
        plt.ylabel("Cache Hit Ratio (%)")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig2_cache.png"), dpi=300)
        plt.close()
        
    def plot_ablation(self, df: pd.DataFrame):
        """Ablation Study Bar Charts"""
        # Load Balance
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x="Method", y="LoadBalance", hue="Method", palette="viridis", legend=False)
        plt.title("Ablation Study: Load Balance Index (Lower is Better)")
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig5_load_balance.png"), dpi=300)
        plt.close()
        
        # Migration Success
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x="Method", y="MigrationSuccess", hue="Method", palette="magma", legend=False)
        plt.title("Ablation Study: Migration Success Rate")
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig8_migration.png"), dpi=300)
        plt.close()
        
    def plot_prediction_accuracy(self, df: pd.DataFrame):
        """Prediction Error Bar Chart (Fig 1)"""
        plt.figure(figsize=(10, 6))
        # Only plot Proposed vs Base Paper
        df_sub = df[df['Method'].isin(['Base Paper (HKPSO+MDDQN+STD3)', 'Proposed (Generative Twin)'])]
        sns.barplot(data=df_sub, x="Method", y="PredError", hue="Method", palette="Set2", legend=False)
        plt.title("Prediction Error (MAPE)")
        plt.ylabel("Error Fraction")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "fig1_pred_accuracy.png"), dpi=300)
        plt.close()
