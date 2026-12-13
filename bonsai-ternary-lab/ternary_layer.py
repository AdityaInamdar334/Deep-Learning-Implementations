import torch
import torch.nn as nn
import torch.nn.functional as F

class TernaryLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(
                out_features,
                in_features
            ) * 0.1
        )
        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )
    def forward(self, x):
        with torch.no_grad():
            scale = (
                self.weight.abs()
                .mean(
                    dim=1,
                    keepdim=True
                )
                .clamp_min(1e-8)
            )
            ternary = torch.clamp(
                torch.round(
                    self.weight / scale
                ),
                -1,
                1
            )
            quantized = ternary * scale
        effective_weight = (
            self.weight
            + (
                quantized - self.weight
            ).detach()
        )
        return F.linear(
            x,
            effective_weight,
            self.bias
        )
