# owner: Janice Adams
"""
MLP size presets for Lorenz-63. Build with uqcore.mlp.build_mlp(3, **CONFIG).

PAPER_MLP_CONFIG matches the paper's Table "Neural network training setup":
3 hidden layers of 64 Leaky ReLU neurons, 8,771 parameters.
"""

from uqcore.mlp import build_mlp, count_params  # noqa: F401

STATE_DIM = 3

PAPER_MLP_CONFIG = dict(width=64, n_hidden=3)

# small config for fast smoke tests of the whole pipeline
TINY_MLP_CONFIG = dict(width=16, n_hidden=2)
