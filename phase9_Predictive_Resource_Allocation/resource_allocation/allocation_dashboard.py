import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

class AllocationDashboard:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def plot_training_metrics(self, csv_path: str):
        if not os.path.exists(csv_path):
            return
            
        df = pd.read_csv(csv_path)
        window = 20
        
        # Graph 1: Reward
        plt.figure(figsize=(10, 5))
        df['Reward_Smooth'] = df['Reward'].rolling(window=window, min_periods=1).mean()
        plt.plot(df['Episode'], df['Reward'], alpha=0.3, color='blue', label='Raw Reward')
        plt.plot(df['Episode'], df['Reward_Smooth'], color='blue', linewidth=2, label=f'Moving Avg ({window})')
        plt.title('STD3 Training: Reward vs Episode')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, 'training_reward.png'))
        plt.close()
        
        # Graph 2: Loss
        plt.figure(figsize=(10, 5))
        df['Critic_Smooth'] = df['CriticLoss'].rolling(window=window, min_periods=1).mean()
        plt.plot(df['Episode'], df['CriticLoss'], alpha=0.3, color='orange', label='Raw Critic Loss')
        plt.plot(df['Episode'], df['Critic_Smooth'], color='red', linewidth=2, label=f'Smoothed Critic Loss')
        plt.title('STD3 Training: Critic Loss vs Episode')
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
        
        def plot_bar(metric_col: str, title: str, ylabel: str, filename: str, color: str):
            plt.figure(figsize=(10, 6))
            values = eval_df[metric_col].tolist()
            bars = plt.bar(methods, values, color=color)
            plt.title(title)
            plt.ylabel(ylabel)
            plt.xticks(rotation=45)
            plt.grid(axis='y', alpha=0.7)
            
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2, yval, round(yval, 2), ha='center', va='bottom')
                
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, filename))
            plt.close()
            
        # Graph 3: Success Rate
        plot_bar('SuccessRate', 'Task Success Rate Comparison', 'Success Rate (%)', 'success_rate.png', 'green')
        
        # Graph 4: Failure Rate
        plot_bar('FailureRate', 'Deadline Failure Rate Comparison', 'Failure Rate (%)', 'failure_rate.png', 'red')
        
        # Graph 5: CPU Utilization
        plot_bar('CPU_Util', 'Average CPU Utilization', 'CPU Fraction (0-1)', 'cpu_utilization.png', 'orange')
        
        # Graph 6: Delay
        plot_bar('AvgDelay', 'Average Task Delay Comparison', 'Delay (s)', 'avg_delay.png', 'purple')
        
        # Graph 7: Throughput
        plot_bar('Throughput', 'System Throughput Comparison', 'Processed Workload (GHz)', 'throughput.png', 'blue')
        
    def plot_allocation_distribution(self, allocation_history: list, method_name: str):
        """Graph 8: Resource Allocation Distribution over time."""
        if not allocation_history:
            return
            
        data = np.array(allocation_history) # Shape: (time_slots, K)
        plt.figure(figsize=(12, 6))
        
        bottom = np.zeros(len(data))
        for k in range(data.shape[1]):
            plt.bar(range(len(data)), data[:, k], bottom=bottom, label=f'Task {k+1}')
            bottom += data[:, k]
            
        plt.title(f'Resource Allocation Distribution ({method_name})')
        plt.xlabel('Time Slot')
        plt.ylabel('CPU Allocation Fraction')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'allocation_dist_{method_name}.png'))
        plt.close()
