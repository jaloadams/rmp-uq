# owner: Janice Adams
"""
MLP size presets for KS (d = 200). Build with uqcore.mlp.build_mlp(STATE_DIM, **CONFIG).

PAPER_MLP_CONFIG matches the paper's Table "Neural network training setup":
4 hidden layers of 256 Leaky ReLU neurons, 300,232 parameters.
"""

from uqcore.mlp import build_mlp, count_params  # noqa: F401

STATE_DIM = 200

PAPER_MLP_CONFIG = dict(width=256, n_hidden=4)

# smaller configs for fast passes / smoke tests
SMALL_MLP_CONFIG = dict(width=128, n_hidden=3)
TINY_MLP_CONFIG = dict(width=32, n_hidden=2)
