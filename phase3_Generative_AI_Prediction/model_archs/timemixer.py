import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleMixing(nn.Module):
    """Simple Multi-Scale Time Mixing Block."""
    def __init__(self, d_model, seq_len, d_ff, dropout):
        super().__init__()
        self.time_mix = nn.Sequential(
            nn.Linear(seq_len, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, seq_len)
        )
        self.feature_mix = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        
        # Time Mixing
        res = x
        x_time = x.transpose(1, 2) # (batch, d_model, seq_len)
        x_time = self.time_mix(x_time)
        x_time = x_time.transpose(1, 2)
        x = self.norm1(res + self.dropout(x_time))
        
        # Feature Mixing
        res = x
        x_feat = self.feature_mix(x)
        x = self.norm2(res + self.dropout(x_feat))
        
        return x


class TimeMixerModel(nn.Module):
    """
    Lightweight TimeMixer-inspired architecture for LSTF.
    Optimized for CPU inference.
    """
    def __init__(
        self,
        num_features: int,
        c_out: int,
        seq_len: int,
        pred_len: int,
        d_model: int = 64,
        heads: int = 4,
        layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.2,
        **kwargs
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        
        # Embedding
        self.value_embedding = nn.Linear(num_features, d_model)
        self.position_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))
        self.dropout = nn.Dropout(dropout)
        
        # Mixing Layers
        self.layers = nn.ModuleList([
            MultiScaleMixing(d_model, seq_len, d_ff, dropout)
            for _ in range(layers)
        ])
        
        # Projection to Prediction Horizon
        # We project the time dimension from seq_len to pred_len
        self.time_proj = nn.Linear(seq_len, pred_len)
        
        # Projection to output features
        self.feature_proj = nn.Linear(d_model, c_out)

    def forward(self, x: torch.Tensor, x_dec: torch.Tensor = None) -> torch.Tensor:
        """
        x: (batch, seq_len, num_features)
        """
        # Embed
        x = self.value_embedding(x) + self.position_embedding
        x = self.dropout(x)
        
        # Mix
        for layer in self.layers:
            x = layer(x)
            
        # Project Time: (B, seq_len, d_model) -> (B, d_model, seq_len) -> (B, d_model, pred_len)
        x = x.transpose(1, 2)
        x = self.time_proj(x)
        x = x.transpose(1, 2) # (B, pred_len, d_model)
        
        # Project Features
        out = self.feature_proj(x) # (B, pred_len, c_out)
        
        return out
