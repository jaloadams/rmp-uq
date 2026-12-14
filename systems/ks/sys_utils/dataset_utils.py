# owner: Janice Adams
"""
KS training data, with a switch between two schemes (DATA_MODE):

  "trajectories" (default; same scheme as the FNO systems)
      n_trajectories trajectories from random smooth initial conditions,
      burn-in dropped, split 70/20/10 by whole trajectory. Total pairs ~= n_samples.

  "paper" (the MLP paper's original scheme)
      one long trajectory from the paper's initial condition
      u(y, 0) = sin(y) exp(-(y - 10)^2 / 2), n_samples pairs, burn-in dropped,
      pairs split 70/20/10 at random; plus separate held-out trajectories
      (random initial conditions, different seed) for rollout tests and the
      UQ initial condition.

Integrator: METHOD = "etdrk4" (default, fast) or "rk45" (the paper's stated
integrator; slow for long runs -- see numerical_functions.py).

Generated arrays are cached to Data/Datasets/training_data/ (an .npz keyed by
the settings) so the MC and UQ notebooks reload exactly the same held-out
trajectory. The burn-in (time units dropped from the start of each run; 0 keeps the
transient from the random initial condition, like the Lorenz-63 "original" scheme) is part of
the cache name. At the paper's size (500,000 pairs x 200 points, float64) the
cache file is ~0.8 GB.
"""

import os

import numpy as np
import torch

from uqcore.data_utils import (  # noqa: F401
    RegressionDataset, choose_batch_size, downsample, generate_pairs,
    TrajectoryDataModule, PairSplitDataModule,
)

from . import numerical_functions as nf

DATA_MODES = ("trajectories", "paper")


def data_cache_path(data_mode, n_samples, dt, seed, n_trajectories, n_held_out, held_out_length,
                    method, N, burn_in=100.0, cache_dir="Data/Datasets/training_data/"):
    name = f"ks_N{N}_{data_mode}_n{n_samples}_dt{dt:g}_seed{seed}_{method}_burn{burn_in:g}"
    name += f"_ntraj{n_trajectories}" if data_mode == "trajectories" else f"_heldout{n_held_out}x{held_out_length:g}"
    return os.path.join(cache_dir, name + ".npz")


def load_or_generate_data(data_mode="trajectories", n_samples=500_000, dt=0.02, seed=42,
                          n_trajectories=100, n_held_out=5, held_out_length=20.0, burn_in=100.0,
                          method="etdrk4", N=200, a=25.0,
                          use_cache=True, cache_dir="Data/Datasets/training_data/"):
    """
    Returns dict(ts=[T], y=[N], trajectories=[n_traj, T, N], held_out=None or [n, T_h, N]).

    trajectories mode: n_trajectories trajectories of n_samples // n_trajectories
        pairs each (held_out is None; use the DataModule's test split).
    paper mode: one trajectory of n_samples pairs from the paper's initial
        condition, plus n_held_out separate trajectories of held_out_length
        time units (seed + 1).
    """
    if data_mode not in DATA_MODES:
        raise ValueError(f"data_mode must be one of {DATA_MODES}, got {data_mode!r}")
    path = data_cache_path(data_mode, n_samples, dt, seed, n_trajectories, n_held_out,
                           held_out_length, method, N, burn_in, cache_dir)
    y = nf.ks_grid(N, a)
    if use_cache and os.path.exists(path):
        z = np.load(path)
        print(f"Loaded cached training data: {path}")
        return dict(ts=z["ts"], y=y, trajectories=z["trajectories"],
                    held_out=z["held_out"] if "held_out" in z.files else None)

    if data_mode == "trajectories":
        steps_per_traj = n_samples // n_trajectories
        ts, trajectories = nf.generate_trajectory_ensemble(
            n_trajectories, t_length=steps_per_traj * dt, dt=dt, N=N, a=a,
            burn_in=burn_in, seed=seed, method=method)
        held_out = None
    else:
        ts, traj = nf.generate_long_trajectory(n_samples * dt, dt=dt, N=N, a=a,
                                               burn_in=burn_in, method=method)
        trajectories = traj[None]
        _, held_out = nf.generate_trajectory_ensemble(
            n_held_out, t_length=held_out_length, dt=dt, N=N, a=a,
            burn_in=max(burn_in, 100.0), seed=seed + 1, method=method)   # held-out: always on the attractor

    if use_cache:
        os.makedirs(cache_dir, exist_ok=True)
        arrays = dict(ts=ts, trajectories=trajectories)
        if held_out is not None:
            arrays["held_out"] = held_out
        np.savez(path, **arrays)
        print(f"Saved training data: {path}")
    return dict(ts=ts, y=y, trajectories=trajectories, held_out=held_out)


def make_datamodule(data, data_mode="trajectories", batch_size=256, seed=42,
                    val_split=0.2, test_split=0.1, dtype=torch.float64, setup=True):
    """DataModule for `data` from load_or_generate_data (flat (n, 200) pairs, float64).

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
