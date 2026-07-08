import torch
import torch.nn as nn
import torch.nn.functional as F

class TrueMultiScaleMixing(nn.Module):
    """True Multi-Scale Time Mixing Block with AvgPool1d."""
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
        
        # Macro scale
        macro_seq_len = seq_len // 2
        self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.mix_macro = nn.Sequential(
            nn.Linear(macro_seq_len, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, macro_seq_len)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        
        # Original Resolution
        res = x
        x_time = x.transpose(1, 2) # (batch, d_model, seq_len)
        x_time = self.time_mix(x_time)
        x_time = x_time.transpose(1, 2)
        x1 = self.norm1(res + self.dropout(x_time))
        
        # Macro Resolution
        x_macro = x.transpose(1, 2)
        x_macro_pooled = self.pool2(x_macro)
        x_macro_mixed = self.mix_macro(x_macro_pooled)
        # Upsample using repeat_interleave (since stride=2)
        x_macro_up = x_macro_mixed.repeat_interleave(2, dim=2)
        
        # Handle odd seq_len by slicing if necessary
        if x_macro_up.size(2) > x.size(1):
            x_macro_up = x_macro_up[:, :, :x.size(1)]
        elif x_macro_up.size(2) < x.size(1):
            # Pad if needed, though usually seq_len is even (e.g. 96)
            x_macro_up = F.pad(x_macro_up, (0, x.size(1) - x_macro_up.size(2)))
            
        x_macro_up = x_macro_up.transpose(1, 2)
        x = self.norm2(x1 + self.dropout(x_macro_up))
        
        # Feature Mixing
        res = x
        x_feat = self.feature_mix(x)
        x = self.norm3(res + self.dropout(x_feat))
        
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
            TrueMultiScaleMixing(d_model, seq_len, d_ff, dropout)
            for _ in range(layers)
        ])
        
        # Projection to Prediction Horizon
        # We project the time dimension from seq_len to pred_len
        self.time_proj = nn.Linear(seq_len, pred_len)
        
        # Projection to output features (output * 2 for mean and variance)
        self.feature_proj = nn.Linear(d_model, c_out * 2)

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
        out = self.feature_proj(x) # (B, pred_len, c_out * 2)
        
        # Split into mean and variance
        mean, log_var = torch.chunk(out, chunks=2, dim=-1)
        
        # Mean constraint: Apply ReLU for non-negativity constraint
        mean = F.relu(mean)
        
        # Ensure variance is strictly positive
        variance = F.softplus(log_var)
        
        return mean, variance
