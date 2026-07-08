import os
import pandas as pd

class ReportGenerator:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        
    def generate_statistical_summary(self, df_ablation: pd.DataFrame):
        """Generates the final statistical summary table for the ablation study."""
        
        # In a real 10-20 run setup, we would compute mean and std. 
        # Here we just output the DataFrame nicely formatted.
        summary_path = os.path.join(self.output_dir, "statistical_summary.csv")
        df_ablation.to_csv(summary_path, index=False)
        
        # Also create a human-readable text report
        txt_path = os.path.join(self.output_dir, "final_results_report.txt")
        with open(txt_path, "w") as f:
            f.write("="*60 + "\n")
            f.write("  FINAL ABLATION STUDY RESULTS\n")
            f.write("="*60 + "\n\n")
            
            for index, row in df_ablation.iterrows():
                f.write(f"--- {row['Method']} ---\n")
                f.write(f"  Avg Delay: {row['AvgDelay']:.4f} s\n")
                f.write(f"  Throughput: {row['Throughput']:.2f} MB\n")
                f.write(f"  Cache Hit Ratio: {row['CacheHitRatio']:.2f}%\n")
                f.write(f"  Task Success Rate: {row['SuccessRate']:.2f}%\n")
                f.write(f"  Migration Success: {row['MigrationSuccess']:.2f}%\n")
                f.write(f"  Energy Consumed: {row['TotalEnergy']:.2f} J\n")
                f.write(f"  Load Balance Idx: {row['LoadBalance']:.4f}\n\n")
                
        print(f"  Statistical report saved to {txt_path}")
