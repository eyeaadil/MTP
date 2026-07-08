import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

class EvalDashboard:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def plot_training_metrics(self, csv_path: str):
        if not os.path.exists(csv_path):
            return
            
        df = pd.read_csv(csv_path)
        
        # Graph 1: Reward
        plt.figure(figsize=(10, 5))
        
        # Smoothing function for better visualization
        window = 20
        df['Reward_Smooth'] = df['Reward'].rolling(window=window, min_periods=1).mean()
        
        plt.plot(df['Episode'], df['Reward'], alpha=0.3, color='blue', label='Raw Reward')
        plt.plot(df['Episode'], df['Reward_Smooth'], color='blue', linewidth=2, label=f'Moving Avg ({window})')
        plt.title('MDDQN Training: Reward vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, 'training_reward.png'))
        plt.close()
        
        # Graph 2: Loss
        plt.figure(figsize=(10, 5))
        df['Loss_Smooth'] = df['Loss'].rolling(window=window, min_periods=1).mean()
        plt.plot(df['Episode'], df['Loss'], alpha=0.3, color='red', label='Raw Loss')
        plt.plot(df['Episode'], df['Loss_Smooth'], color='red', linewidth=2, label=f'Moving Avg ({window})')
        plt.title('MDDQN Training: Loss vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('MSE Loss')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, 'training_loss.png'))
        plt.close()
        
    def plot_evaluation_comparison(self, eval_df: pd.DataFrame):
        if eval_df.empty:
            return
            
        methods = eval_df['Method'].tolist()
        
        # Helper to plot bar charts
        def plot_bar(metric_col: str, title: str, ylabel: str, filename: str, color: str):
            plt.figure(figsize=(10, 6))
            values = eval_df[metric_col].tolist()
            bars = plt.bar(methods, values, color=color)
            plt.title(title)
            plt.ylabel(ylabel)
            plt.xticks(rotation=45)
            plt.grid(axis='y', alpha=0.7)
            
            # Add values on top of bars
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2, yval, round(yval, 2), ha='center', va='bottom')
                
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, filename))
            plt.close()
            
        # Graph 3: Success Rate
        plot_bar('SuccessRate', 'Transmission Success Rate Comparison', 'Success Rate (%)', 'success_rate.png', 'green')
        
        # Graph 4: Delay
        plot_bar('AvgDelay', 'Average Transmission Delay Comparison', 'Delay (s)', 'avg_delay.png', 'orange')
        
        # Graph 5: Failure Rate
        plot_bar('FailureRate', 'Deadline Failure Rate Comparison', 'Failure Rate (%)', 'failure_rate.png', 'red')
        
        # Graph 6: Congestion Reduction (represented by average queue length/load)
        plot_bar('AvgLoad', 'Network Congestion (Average Load)', 'UAV Load (0-1)', 'congestion.png', 'purple')
        
        # Graph 7: Throughput
        plot_bar('Throughput', 'System Throughput Comparison', 'Transmitted Bits (MB)', 'throughput.png', 'blue')
