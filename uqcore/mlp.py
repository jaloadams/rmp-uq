# owner: Janice Adams
"""
MLP time-stepper used by the MLP systems (Lorenz-63, Kuramoto-Sivashinsky):
x_{t+1} = F_theta(x_t), Leaky ReLU hidden layers, linear output layer.

Same architecture as old/legacy_mlp/models.py::base_MLP (n_hidden hidden
layers of width `width`; parameters named net.0.weight, net.0.bias, ...).

Paper configurations (Table "Neural network training setup"):
  Lorenz-63: build_mlp(3, width=64, n_hidden=3)    -> 8,771 parameters
  KS:        build_mlp(200, width=256, n_hidden=4) -> 300,232 parameters

The state is a flat (d,) vector, so the shared UQ code takes
state_shape=(d,) for these models (the model sees inputs of shape (1, d)).
"""

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim=None, width=64, n_hidden=3,
                 negative_slope=0.01, final_layer_bias=True):
        """
        Args:
            in_dim: state dimension d
            out_dim: output dimension (defaults to in_dim)
            width: neurons per hidden layer
            n_hidden: number of hidden layers (>= 1)
            negative_slope: Leaky ReLU slope (0.01 = torch default, the paper's choice)
            final_layer_bias: bias on the output layer
        """
        super().__init__()
        if n_hidden < 1:
            raise ValueError("n_hidden must be >= 1")
        out_dim = in_dim if out_dim is None else out_dim
        self.in_dim, self.out_dim = in_dim, out_dim

        layers = [nn.Linear(in_dim, width), nn.LeakyReLU(negative_slope)]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(width, width), nn.LeakyReLU(negative_slope)]
        layers.append(nn.Linear(width, out_dim, bias=final_layer_bias))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_mlp(in_dim, out_dim=None, width=64, n_hidden=3, negative_slope=0.01,
              final_layer_bias=True, dtype=torch.float64):
    """Build an MLP, cast to `dtype` (float64 by default, as in the paper)."""
    return MLP(in_dim, out_dim=out_dim, width=width, n_hidden=n_hidden,
               negative_slope=negative_slope, final_layer_bias=final_layer_bias).to(dtype)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
