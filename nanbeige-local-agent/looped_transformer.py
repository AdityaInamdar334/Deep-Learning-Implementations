import torch
import torch.nn as nn

class LoopedTransformer(nn.Module):
    def __init__(
        self,
        hidden_size=128,
        heads=4,
        loops=3
    ):
        super().__init__()
        self.loops = loops
        self.block = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=heads,
            dim_feedforward=512,
            batch_first=True
        )
    def forward(self, x):
        for _ in range(self.loops):
            x = self.block(x)
        return x

model = LoopedTransformer()
x = torch.randn(1, 32, 128)
output = model(x)
parameters = sum(
    p.numel()
    for p in model.parameters()
)
print("Output shape:", output.shape)
print("Parameters:", parameters)
