"""
Prediction Dashboard
====================
Generates visualization plots comparing actual values to Forecast Model predictions
on the test dataset using IEEE publication standards.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


COLORS = ['#2196F3', '#FF5722', '#4CAF50', '#9C27B0', '#FF9800', '#F44336', '#607D8B']

def _setup_style():
    plt.rcParams.update({
        'figure.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 12,
        'lines.linewidth': 2.0,
    })

def plot_master_dashboard(
    x_test: np.ndarray,
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    feature_idx: int, 
    feature_name: str,
    train_losses: list,
    val_losses: list,
    output_dir: str
):
    """Generate a single dashboard containing all required plots for a specific feature."""
    _setup_style()
    fig, axs = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle(f'Forecast Model LSTF Dashboard: {feature_name}', fontsize=20, fontweight='bold', y=0.98)
    
    # Flatten axs for easier indexing
    axs = axs.flatten()
    
    # ---------------------------------------------------------
    # Plot 1: Training vs Validation Loss
    # ---------------------------------------------------------
    ax_loss = axs[0]
    epochs = np.arange(1, len(train_losses) + 1)
    ax_loss.plot(epochs, train_losses, color=COLORS[0], label='Training Loss')
    if val_losses:
        ax_loss.plot(epochs, val_losses, color=COLORS[1], label='Validation Loss')
        best_epoch = np.argmin(val_losses)
        best_val_loss = val_losses[best_epoch]
        ax_loss.scatter(best_epoch + 1, best_val_loss, color='red', s=100, marker='*', zorder=5, label=f'Best Epoch ({best_epoch+1})')
        ax_loss.annotate(f'Min Val: {best_val_loss:.4f}', 
                         (best_epoch + 1, best_val_loss),
                         textcoords="offset points", xytext=(10,10), ha='center', fontsize=10,
                         bbox=dict(boxstyle="round,pad=0.3", edgecolor="red", facecolor="white", alpha=0.8))
        
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('MSE Loss')
    ax_loss.set_title('Training and Validation Curves')
    ax_loss.set_yscale('log')
    ax_loss.legend()

    # ---------------------------------------------------------
    # Plot 2: Historical + Forecast Plot (LSTF)
    # ---------------------------------------------------------
    ax_lstf = axs[1]
    sample_idx = len(x_test) // 2
    
    hist = x_test[sample_idx, :, feature_idx]
    actual_future = y_true[sample_idx, :, feature_idx]
    pred_future = y_pred[sample_idx, :, feature_idx]
    
    hist_len = len(hist)
    pred_len = len(actual_future)
    
    t_hist = np.arange(hist_len)
    t_future = np.arange(hist_len, hist_len + pred_len)
    
    ax_lstf.plot(t_hist, hist, color=COLORS[6], label='History (96 slots)')
    ax_lstf.plot(t_future, actual_future, color=COLORS[2], label='Ground Truth (24 slots)')
    ax_lstf.plot(t_future, pred_future, color=COLORS[1], linestyle='--', label='Prediction')
    
    # Vertical dashed separator and shaded forecast horizon
    ax_lstf.axvline(x=hist_len, color='gray', linestyle=':', linewidth=2, alpha=0.8)
    ax_lstf.axvspan(hist_len, hist_len + pred_len - 1, color='lightgray', alpha=0.3, label='Forecast Horizon')
    
    # Annotate metrics for this sample
    sample_mae = mean_absolute_error(actual_future, pred_future)
    sample_rmse = np.sqrt(mean_squared_error(actual_future, pred_future))
    metric_text = f"Sample Metrics:\nMAE: {sample_mae:.2f}\nRMSE: {sample_rmse:.2f}"
    ax_lstf.text(0.05, 0.95, metric_text, transform=ax_lstf.transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax_lstf.set_xlabel('Time Steps')
    ax_lstf.set_ylabel('Magnitude')
    ax_lstf.set_title('Multi-Step Forecast Visualization')
    ax_lstf.legend(loc='upper right')

    # ---------------------------------------------------------
    # Plot 3: Residual Histogram with KDE
    # ---------------------------------------------------------
    ax_hist = axs[2]
    actual_all = y_true[:, :, feature_idx].flatten()
    pred_all = y_pred[:, :, feature_idx].flatten()
    residuals = actual_all - pred_all
    
    # Plot histogram
    ax_hist.hist(residuals, bins=50, density=True, color=COLORS[3], alpha=0.6, edgecolor='black')
    
    # KDE
    try:
        kde = stats.gaussian_kde(residuals)
        x_vals = np.linspace(residuals.min(), residuals.max(), 200)
        ax_hist.plot(x_vals, kde(x_vals), color='darkblue', linewidth=2, label='KDE')
    except Exception:
        pass # Handle cases with zero variance
        
    ax_hist.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    
    mean_res = np.mean(residuals)
    std_res = np.std(residuals)
    skew_res = stats.skew(residuals)
    
    stats_text = f"Mean: {mean_res:.3f}\nStd Dev: {std_res:.3f}\nSkewness: {skew_res:.3f}"
    ax_hist.text(0.95, 0.95, stats_text, transform=ax_hist.transAxes, fontsize=10,
                 verticalalignment='top', horizontalalignment='right', 
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                 
    ax_hist.set_xlabel('Residual Error (Actual - Predicted)')
    ax_hist.set_ylabel('Density')
    ax_hist.set_title('Residual Distribution')
    ax_hist.legend()

    # ---------------------------------------------------------
    # Plot 4: Scatter Plot (Actual vs Predicted)
    # ---------------------------------------------------------
    ax_scat = axs[3]
    ax_scat.scatter(actual_all, pred_all, alpha=0.4, color=COLORS[0], s=20)
    
    min_val = min(actual_all.min(), pred_all.min())
    max_val = max(actual_all.max(), pred_all.max())
    
    # Avoid identical min/max causing errors
    if min_val == max_val:
        max_val += 1.0
        
    ax_scat.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2, label='Ideal Fit')
    ax_scat.set_xlim([min_val, max_val])
    ax_scat.set_ylim([min_val, max_val])
    ax_scat.set_aspect('equal', adjustable='box')
    
    r2 = r2_score(actual_all, pred_all)
    pearson_r, _ = stats.pearsonr(actual_all, pred_all) if np.std(actual_all) > 0 and np.std(pred_all) > 0 else (0.0, 0.0)
    
    ax_scat.text(0.05, 0.95, f"R²: {r2:.4f}\nPearson r: {pearson_r:.4f}", transform=ax_scat.transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                 
    ax_scat.set_xlabel('Actual Values')
    ax_scat.set_ylabel('Predicted Values')
    ax_scat.set_title('Prediction Scatter Plot')
    ax_scat.legend(loc='lower right')

    # ---------------------------------------------------------
    # Plot 5: Forecast Error Growth (Horizon vs Metrics)
    # ---------------------------------------------------------
    ax_err = axs[4]
    
    # Calculate metrics for each horizon step specifically for this feature
    h_steps = y_true.shape[1]
    mae_h = np.zeros(h_steps)
    rmse_h = np.zeros(h_steps)
    
    for h in range(h_steps):
        true_h = y_true[:, h, feature_idx]
        pred_h = y_pred[:, h, feature_idx]
        mae_h[h] = mean_absolute_error(true_h, pred_h)
        rmse_h[h] = np.sqrt(mean_squared_error(true_h, pred_h))

            
    steps_arr = np.arange(1, h_steps + 1)
    
    ax_err.plot(steps_arr, mae_h, color=COLORS[0], marker='o', label='MAE(h)')
    ax_err.plot(steps_arr, rmse_h, color=COLORS[1], marker='s', label='RMSE(h)')
    
    ax_err.set_xlabel('Forecast Horizon (Steps)')
    ax_err.set_ylabel('Error Magnitude (MAE / RMSE)')
    ax_err.set_title('Forecast Error Growth over Horizon')
    ax_err.legend(loc='upper left')
    

    
    # ---------------------------------------------------------
    # Plot 6: Metrics Table
    # ---------------------------------------------------------
    ax_tab = axs[5]
    ax_tab.axis('tight')
    ax_tab.axis('off')
    
    overall_mae = np.mean(mae_h)
    overall_rmse = np.sqrt(mean_squared_error(actual_all, pred_all))
    overall_mse = mean_squared_error(actual_all, pred_all)
    overall_r2 = r2
    
    mask_all = actual_all != 0
    
    overall_smape = metrics_dict.get('overall_smape', 0.0) if 'metrics_dict' in locals() else 0.0 # Will calculate manually for now
    denominator = (np.abs(actual_all) + np.abs(pred_all)) / 2.0
    overall_smape = np.mean(np.abs((actual_all[mask_all] - pred_all[mask_all]) / denominator[mask_all])) * 100 if np.any(mask_all) else 0.0
    data_range = np.max(actual_all) - np.min(actual_all)
    overall_nrmse = (overall_rmse / data_range) if data_range != 0 else 0.0

    cell_text = [
        ["MSE", f"{overall_mse:.4f}"],
        ["RMSE", f"{overall_rmse:.4f}"],
        ["NRMSE", f"{overall_nrmse:.4f}"],
        ["MAE", f"{overall_mae:.4f}"],
        ["SMAPE", f"{overall_smape:.2f}%"],
        ["R²", f"{overall_r2:.4f}"],
        ["Pearson r", f"{pearson_r:.4f}"]
    ]
    
    table = ax_tab.table(cellText=cell_text, colLabels=["Metric", "Value"], loc='center', cellLoc='center')
    table.scale(1, 2)
    table.set_fontsize(14)
    ax_tab.set_title(f"Overall Metrics Summary", y=0.9)
    
    plt.tight_layout()
    fig.subplots_adjust(top=0.92)
    
    pdf_path = os.path.join(output_dir, f"dashboard_summary_{feature_name}.pdf")
    png_path = os.path.join(output_dir, f"dashboard_summary_{feature_name}.png")
    
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight')
    fig.savefig(png_path, format='png', bbox_inches='tight')
    plt.close(fig)

def generate_advanced_plots(y_true: np.ndarray, y_pred: np.ndarray, feature_idx: int, feature_name: str, output_dir: str):
    """Generate QQ plot and Rolling Error plots."""
    _setup_style()
    actual_all = y_true[:, :, feature_idx].flatten()
    pred_all = y_pred[:, :, feature_idx].flatten()
    residuals = actual_all - pred_all
    
    # 1. QQ Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title(f'QQ Plot of Residuals: {feature_name}')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"qq_plot_{feature_name}.pdf"), format='pdf', bbox_inches='tight')
    plt.close(fig)
    
    # 2. Rolling MAE and RMSE
    # We compute rolling error across samples for the first horizon step to see stability over time
    if len(y_true) > 20:
        window = min(50, len(y_true) // 4)
        true_t0 = y_true[:, 0, feature_idx]
        pred_t0 = y_pred[:, 0, feature_idx]
        
        rolling_mae = pd.Series(np.abs(true_t0 - pred_t0)).rolling(window=window).mean()
        rolling_rmse = pd.Series((true_t0 - pred_t0)**2).rolling(window=window).apply(lambda x: np.sqrt(x.mean()), raw=True)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(rolling_mae, label=f'Rolling MAE (window={window})', color=COLORS[0])
        ax.plot(rolling_rmse, label=f'Rolling RMSE (window={window})', color=COLORS[1])
        ax.set_xlabel('Sample Index (Time)')
        ax.set_ylabel('Error')
        ax.set_title(f'Rolling Error over Test Set: {feature_name}')
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, f"rolling_errors_{feature_name}.pdf"), format='pdf', bbox_inches='tight')
        plt.close(fig)

def generate_prediction_dashboard(
    x_test: np.ndarray,
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    feature_columns: list, 
    output_dir: str,
    train_losses: list,
    val_losses: list
) -> None:
    """Generate all prediction dashboard plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, feature_name in enumerate(feature_columns):
        clean_name = feature_name.replace("_uav0", "").replace("_", " ").title()
        
        # Check if feature has almost zero variance
        feature_max = np.max(y_true[:, :, idx])
        if feature_max < 1e-3:
            print(f"\nWARNING: {feature_name} has practically zero variance in the dataset (max < 1e-3).")
            print("Skipping dashboard generation for this feature to avoid misleading zero-scale graphs.\n")
        else:
            plot_master_dashboard(x_test, y_true, y_pred, idx, clean_name, train_losses, val_losses, output_dir)
            generate_advanced_plots(y_true, y_pred, idx, clean_name, output_dir)
            
    print(f"  IEEE-Quality LSTF Prediction Dashboard generated in: {output_dir}")
