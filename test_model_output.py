import sys
import os
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'phase3_Generative_AI_Prediction')))
from model_archs.timemixer import TimeMixerModel

# Instantiate the model with dummy dimensions
model = TimeMixerModel(num_features=10, c_out=1, seq_len=96, pred_len=24)

# Create a dummy input tensor of shape (Batch, Seq_Len, Features)
dummy_input = torch.randn(1, 96, 10)

# Run a forward pass
output = model(dummy_input)

print(f"Output Type: {type(output)}")
if isinstance(output, tuple):
    print(f"Tuple Length: {len(output)}")
    print(f"Element 0 (Mean) Shape: {output[0].shape}")
    print(f"Element 1 (Variance) Shape: {output[1].shape}")
