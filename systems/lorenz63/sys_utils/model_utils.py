# owner: Janice Adams
"""
Checkpoint path naming for Lorenz-63. save/load come from uqcore.model_io.

lorenz63_config_key encodes what identifies a trained model (architecture,
time step, training-data scheme) and is reused, unchanged, as the
config_key for uqcore's gen_mc_dataset_path / gen_uq_rollout_path.
"""

import os

from uqcore.model_io import save_model, load_model, config_hash  # noqa: F401


def lorenz63_config_key(config, dt=0.01, data_mode="trajectories"):
    """e.g. 'l63_mlp_w64_h3_dt0.01_trajectories'"""
    return f"l63_mlp_w{config['width']}_h{config['n_hidden']}_dt{dt:g}_{data_mode}"


def gen_model_path(config, dt=0.01, data_mode="trajectories", base_dir="Data/Trained Models/",
                   run_label=None, create=True):
    """Build the save directory for a trained model (and create it, unless create=False;
    pass create=False when only loading, so a mistyped label doesn't leave an empty folder)."""
    name = lorenz63_config_key(config, dt=dt, data_mode=data_mode)
    if run_label is not None:
        name += f"_{run_label}"
    save_dir = os.path.join(base_dir, name)
    if create:
        os.makedirs(save_dir, exist_ok=True)
    return save_dir
