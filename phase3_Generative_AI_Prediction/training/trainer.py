"""
Trainer
=======
Training pipeline for the Forecast Model.
Includes training loop, early stopping, and model checkpointing.
"""

import os
import random
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import autocast, GradScaler
from typing import Tuple


class ModelTrainer:
    """Trainer for Time-Series models."""
    
    def __init__(self, model: nn.Module, learning_rate: float = 5e-4, epochs: int = 50, feature_weights: list = None):
        self.model = model
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.optimizer = AdamW(model.parameters(), lr=learning_rate)
        # SmoothL1Loss (Huber) to prevent gradient explosions from extreme traffic spikes
        self.criterion = nn.SmoothL1Loss(reduction='none' if feature_weights else 'mean')
        self.feature_weights = torch.tensor(feature_weights, dtype=torch.float32) if feature_weights else None
        
        self.scaler = GradScaler() if torch.cuda.is_available() else None
        
        # Schedulers
        self.base_scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
        try:
            warmup = LinearLR(self.optimizer, start_factor=0.1, total_iters=5)
            self.scheduler = SequentialLR(self.optimizer, schedulers=[warmup, self.base_scheduler], milestones=[5])
        except Exception:
            self.scheduler = self.base_scheduler
        
    def _set_seeds(self, seed: int = 42):
        """Set deterministic random seeds."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
    def _save_model_summary(self, save_dir: str):
        """Save model summary to a text file."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        summary = (
            "Model Summary\n"
            "=============\n"
            f"Total Parameters:     {total_params:,}\n"
            f"Trainable Parameters: {trainable_params:,}\n"
            f"Model Architecture:\n{str(self.model)}\n"
        )
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "model_summary.txt"), "w") as f:
            f.write(summary)
        

    def train(
        self,
        X_train: torch.Tensor,
        Y_train: torch.Tensor,
        X_val: torch.Tensor,
        Y_val: torch.Tensor,
        epochs: int = 20,
        batch_size: int = 32,
        patience: int = 5,
        save_path: str = "forecast_model.pt"
    ) -> Tuple[list, list]:
        """
        Train the model with early stopping.
        
        Returns:
            train_losses, val_losses
        """
        self._set_seeds(42)
        save_dir = os.path.dirname(save_path) or '.'
        self._save_model_summary(save_dir)
        
        # Save training config
        config = {
            "Seed": 42,
            "Window": self.model.seq_len,
            "Prediction Length": self.model.pred_len,
            "Learning Rate": self.learning_rate,
            "Epochs": epochs,
            "Batch Size": batch_size
        }
        with open(os.path.join(save_dir, "training_config.json"), "w") as f:
            json.dump(config, f, indent=4)
            
        train_dataset = torch.utils.data.TensorDataset(X_train, Y_train)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        train_losses = []
        val_losses = []
        history_records = []
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0
        
        print(f"\n  Starting Forecast Model Training ({epochs} epochs)...")
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            
            for batch_X, batch_Y in train_loader:
                self.optimizer.zero_grad()
                
                if self.scaler:
                    with autocast():
                        mean, variance = self.model(batch_X)
                        if isinstance(self.criterion, nn.GaussianNLLLoss):
                            loss_unreduced = self.criterion(mean, batch_Y, variance)
                        else:
                            loss_unreduced = self.criterion(mean, batch_Y)
                        if self.feature_weights is not None:
                            weights = self.feature_weights.to(loss_unreduced.device)
                            loss_unreduced = loss_unreduced * weights
                        loss = loss_unreduced.mean()
                    
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    mean, variance = self.model(batch_X)
                    if isinstance(self.criterion, nn.GaussianNLLLoss):
                        loss_unreduced = self.criterion(mean, batch_Y, variance)
                    else:
                        loss_unreduced = self.criterion(mean, batch_Y)
                    
                    if self.feature_weights is not None:
                        weights = self.feature_weights.to(loss_unreduced.device)
                        loss_unreduced = loss_unreduced * weights
                        
                    loss = loss_unreduced.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                epoch_loss += loss.item() * batch_X.size(0)
                
            epoch_loss /= len(train_loader.dataset)
            train_losses.append(epoch_loss)
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_mean, val_variance = self.model(X_val)
                if isinstance(self.criterion, nn.GaussianNLLLoss):
                    val_loss_unreduced = self.criterion(val_mean, Y_val, val_variance)
                else:
                    val_loss_unreduced = self.criterion(val_mean, Y_val)
                
                if self.feature_weights is not None:
                    weights = self.feature_weights.to(val_loss_unreduced.device)
                    val_loss_unreduced = val_loss_unreduced * weights
                    
                val_loss = val_loss_unreduced.mean().item()
            val_losses.append(val_loss)
            
            # Step the CosineAnnealingLR scheduler
            self.scheduler.step()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:2d}/{epochs} | Train Loss: {epoch_loss:.6f} | Val Loss: {val_loss:.6f}")
            
            history_records.append({
                "Epoch": epoch + 1,
                "Train Loss": epoch_loss,
                "Validation Loss": val_loss,
                "Learning Rate": current_lr
            })
                
            # Early stopping and checkpointing
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                patience_counter = 0
                os.makedirs(save_dir, exist_ok=True)
                torch.save(self.model.state_dict(), save_path) # Save Best model
                print(f"    -> Val Loss improved. Saving model. (Patience: {patience_counter}/{patience})")
            else:
                patience_counter += 1
                print(f"    -> Val Loss did not improve. (Patience: {patience_counter}/{patience})")
                
            # Save Last model
            os.makedirs(save_dir, exist_ok=True)
            torch.save(self.model.state_dict(), os.path.join(save_dir, "forecast_model_last.pt"))
                
            if patience_counter >= patience:
                print(f"  [!] Early stopping triggered at epoch {epoch+1}!")
                break
                
        # Save training history
        pd.DataFrame(history_records).to_csv(os.path.join(save_dir, "training_history.csv"), index=False)
                
        print(f"  Training complete. Best Val Loss: {best_val_loss:.6f} at Epoch {best_epoch}")
        return train_losses, val_losses
