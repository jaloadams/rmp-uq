# owner: Janice Adams
"""
Lorenz-63 training data, with a switch between two schemes (DATA_MODE):

  "trajectories" (default; same scheme as the FNO systems)
      n_trajectories trajectories from random initial conditions, burn-in
      dropped, split 70/20/10 by whole trajectory, so test pairs aren't
      correlated with training pairs and the test trajectories are clean
      held-out rollouts. Total pairs ~= n_samples.

  "paper" (the MLP paper's original scheme)
      one long trajectory of n_samples pairs, burn-in dropped, pairs split
      70/20/10 at random. Separate held-out trajectories (random initial
      conditions, different seed) are generated for rollout tests and for
      the UQ initial condition.

  "original" (the scheme the original Colab notebook actually used)
      n_trajectories trajectories of n_samples // n_trajectories pairs each
      (100 x 10 time units), initial conditions uniform on [-15, 15]^3, NO
      burn-in (trajectories start off the attractor), RK45 at rtol 1e-10 /
      atol 1e-11, pairs split 70/20/10 at random. The Colab run used
      seed=None; here the seed is fixed. Separate held-out trajectories
      (normal initial conditions with burn-in, so on the attractor; seed + 1)
      are generated for rollout tests, as in "paper" mode.

Generated arrays are cached to Data/Datasets/training_data/ (an .npz keyed by
the settings), so the MC and UQ notebooks reload exactly the same held-out
trajectory instead of regenerating the data.
"""

import os

import numpy as np
import torch

from uqcore.data_utils import (  # noqa: F401
    RegressionDataset, choose_batch_size, downsample, generate_pairs,
    TrajectoryDataModule, PairSplitDataModule,
)

from . import numerical_functions as nf

DATA_MODES = ("trajectories", "paper", "original")


def data_cache_path(data_mode, n_samples, dt, seed, n_trajectories, n_held_out, held_out_length,
                    cache_dir="Data/Datasets/training_data/"):
    name = f"l63_{data_mode}_n{n_samples}_dt{dt:g}_seed{seed}"
    if data_mode in ("trajectories", "original"):
        name += f"_ntraj{n_trajectories}"
    if data_mode in ("paper", "original"):
        name += f"_heldout{n_held_out}x{held_out_length:g}"
    return os.path.join(cache_dir, name + ".npz")


def load_or_generate_data(data_mode="trajectories", n_samples=100_000, dt=0.01, seed=42,
                          n_trajectories=100, n_held_out=5, held_out_length=10.0, burn_in=5.0,
                          use_cache=True, cache_dir="Data/Datasets/training_data/"):
    """
    Returns dict(ts=[T], trajectories=[n_traj, T, 3], held_out=None or [n, T_h, 3]).

    trajectories mode: n_trajectories trajectories of n_samples // n_trajectories
        pairs each (held_out is None; use the DataModule's test split).
    paper mode: one trajectory of n_samples pairs, plus n_held_out separate
        trajectories of held_out_length time units (seed + 1).
    original mode: n_trajectories trajectories (uniform initial conditions, no
        burn-in) of n_samples // n_trajectories pairs each, plus held_out as in paper mode.
    """
    if data_mode not in DATA_MODES:
        raise ValueError(f"data_mode must be one of {DATA_MODES}, got {data_mode!r}")
    path = data_cache_path(data_mode, n_samples, dt, seed, n_trajectories, n_held_out,
                           held_out_length, cache_dir)
    if use_cache and os.path.exists(path):
        z = np.load(path)
        print(f"Loaded cached training data: {path}")
        return dict(ts=z["ts"], trajectories=z["trajectories"],
                    held_out=z["held_out"] if "held_out" in z.files else None)

    if data_mode == "trajectories":
        steps_per_traj = n_samples // n_trajectories
        ts, trajectories = nf.generate_trajectory_ensemble(
            n_trajectories, t_length=steps_per_traj * dt, dt=dt, burn_in=burn_in, seed=seed)
        held_out = None
    else:
        if data_mode == "paper":
            ts, traj = nf.generate_long_trajectory(n_samples * dt, dt=dt, burn_in=burn_in)
            trajectories = traj[None]
        else:  # original
            steps_per_traj = n_samples // n_trajectories
            ts, trajectories = nf.generate_trajectory_ensemble(
                n_trajectories, t_length=steps_per_traj * dt, dt=dt, burn_in=0.0, seed=seed,
                ic_dist="uniform", ic_low=-15.0, ic_high=15.0, atol=1e-11)
        _, held_out = nf.generate_trajectory_ensemble(
            n_held_out, t_length=held_out_length, dt=dt, burn_in=burn_in, seed=seed + 1)

    if use_cache:
        os.makedirs(cache_dir, exist_ok=True)
        arrays = dict(ts=ts, trajectories=trajectories)
        if held_out is not None:
            arrays["held_out"] = held_out
        np.savez(path, **arrays)
        print(f"Saved training data: {path}")
    return dict(ts=ts, trajectories=trajectories, held_out=held_out)


def make_datamodule(data, data_mode="trajectories", batch_size=1024, seed=42,
                    val_split=0.2, test_split=0.1, dtype=torch.float64, setup=True):
    """DataModule for `data` from load_or_generate_data (flat (n, 3) pairs, float64).
    "trajectories" splits by trajectory; "paper" and "original" split pairs at random.

    setup=False skips windowing the data into pairs; dm.get_held_out_trajectory()
    still works (the MC / UQ notebooks use this to get the initial condition
    without materializing the training set)."""
    if data_mode == "trajectories":
        dm = TrajectoryDataModule(data["trajectories"], n_ahead=1, batch_size=batch_size,
                                  val_split=val_split, test_split=test_split, seed=seed,
                                  channel_axis=False, dtype=dtype)
    else:
        dm = PairSplitDataModule(data["trajectories"], n_ahead=1, batch_size=batch_size,
                                 val_split=val_split, test_split=test_split, seed=seed,
                                 channel_axis=False, dtype=dtype,
                                 held_out_trajectories=data["held_out"])
    if setup:
        dm.setup()
    return dm
