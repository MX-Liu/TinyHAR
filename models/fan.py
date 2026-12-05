import torch
from torch import nn
from torch.nn import functional as F


class FANLayer(nn.Module):
    """Project inputs into periodic features and an optional activated branch."""

    def __init__(self, input_dim, output_dim, p_ratio=0.25, activation="gelu", use_p_bias=True):
        super().__init__()
        assert 0 <= p_ratio <= 0.5, "p_ratio must be between 0 and 0.5"
        self.p_ratio = p_ratio
        periodic_dim = int(output_dim * p_ratio)
        other_dim = output_dim - 2 * periodic_dim
        self.fused_dims = (periodic_dim, other_dim)
        self.input_linear = nn.Linear(input_dim, periodic_dim + other_dim, bias=use_p_bias)
        if isinstance(activation, str):
            self.activation = getattr(F, activation)
        else:
            self.activation = activation if activation else lambda x: x

    def forward(self, x):
        periodic, other = self.input_linear(x).split(self.fused_dims, dim=-1)
        return torch.cat((periodic.cos(), periodic.sin(), self.activation(other)), dim=-1)
