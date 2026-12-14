# owner: Janice Adams
"""
Checkpoint path naming for KS. save/load come from uqcore.model_io.

ks_config_key encodes what identifies a trained model (grid size,
architecture, time step, training-data scheme, integrator) and is reused,
unchanged, as the config_key for uqcore's gen_mc_dataset_path /
gen_uq_rollout_path.
"""

import os

from uqcore.model_io import save_model, load_model, config_hash  # noqa: F401


def ks_config_key(config, N=200, dt=0.02, data_mode="trajectories", method="etdrk4"):
    """e.g. 'ks_N200_mlp_w256_h4_dt0.02_trajectories_etdrk4'"""
    return (f"ks_N{N}_mlp_w{config['width']}_h{config['n_hidden']}_dt{dt:g}"
            f"_{data_mode}_{method}")


def gen_model_path(config, N=200, dt=0.02, data_mode="trajectories", method="etdrk4",
                   base_dir="Data/Trained Models/", run_label=None, create=True):
    """Build the save directory for a trained model (and create it, unless create=False;
    pass create=False when only loading, so a mistyped label doesn't leave an empty folder)."""
    name = ks_config_key(config, N=N, dt=dt, data_mode=data_mode, method=method)
    if run_label is not None:
        name += f"_{run_label}"
    save_dir = os.path.join(base_dir, name)
    if create:
        os.makedirs(save_dir, exist_ok=True)
    return save_dir
