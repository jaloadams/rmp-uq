# owner: Janice Adams
"""
Dataset / DataModule utilities shared by every system (MLP and FNO).

Moved here from the two identical copies in systems/lorenz96/sys_utils/ and
systems/kolmogorov/sys_utils/dataset_utils.py; each system's dataset_utils.py
now imports from this module and keeps only what is system-specific
(trajectory loaders, the Kolmogorov paper-baseline split).

Two ways to turn trajectories into (input, target) pairs
---------------------------------------------------------
TrajectoryDataModule (alias FNORegressionDataModule, the old name)
    Split whole *trajectories* into train/val/test first, then window each
    split. Consecutive states of a chaotic trajectory are highly
    autocorrelated, so this keeps near-duplicate pairs from leaking across
    splits, and leaves whole held-out trajectories for rollout tests. This is
    what the FNO systems use.

PairSplitDataModule
    The MLP paper's original scheme: window one (or several) long
    trajectories into pairs, then randomly split the *pairs* 70/20/10. Kept
    so the Lorenz-63 / KS revision can reproduce the paper's setup exactly.

State layout
------------
`channel_axis=True` (default, FNO): pairs are (n, 1, *spatial), channel-first
as neuralop.models.FNO expects. `channel_axis=False` (MLP): pairs are (n, d).

`dtype` sets the tensor dtype of the windowed pairs: float32 for the FNOs,
float64 for the MLP experiments (the paper's MLP runs were double precision).
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from lightning import LightningDataModule


class RegressionDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets

    def __getitem__(self, idx):
        return {"input": self.inputs[idx], "target": self.targets[idx]}

    def __len__(self):
        return len(self.inputs)


def choose_batch_size(n_samples: int) -> int:
    """Return a reasonable batch size based on dataset size."""
    if n_samples < 2_000:
        return 32
    elif n_samples < 20_000:
        return 64
    elif n_samples < 200_000:
        return 128
    elif n_samples < 2_000_000:
        return 256
    else:
        return 512


def downsample(data, dt_in, dt_out):
    """Downsample data along its first (time) axis to match a target timestep."""
    if dt_out < dt_in:
        raise ValueError("dt_out must be >= dt_in (no upsampling allowed)")
    keep_every = max(1, int(round(dt_out / dt_in)))
    return data[::keep_every]


def generate_pairs(trajectory, n_ahead=1, channel_axis=True):
    """
    (input, target) pairs from one trajectory.

    Args:
        trajectory: array [T, *spatial] (e.g. [T, N] for a 1D state, [T, H, W] for 2D)
        n_ahead: steps between input and target (model maps x(t) -> x(t + n_ahead*dt))
        channel_axis: insert a channel axis after the sample axis (FNO layout)

    Returns:
        inputs, targets: arrays [T - n_ahead, 1, *spatial] if channel_axis,
        else [T - n_ahead, *spatial]
    """
    inputs = trajectory[:-n_ahead]
    targets = trajectory[n_ahead:]
    if channel_axis:
        inputs, targets = inputs[:, None], targets[:, None]
    return inputs, targets


class TrajectoryDataModule(LightningDataModule):
    """
    Split whole trajectories into train/val/test, then window each split.

    Args:
        trajectories: array [n_traj, T, *spatial]
        n_ahead: passed to generate_pairs
        batch_size: int, or None to auto-pick via choose_batch_size
        val_split, test_split: fraction of *trajectories* (not samples) held out
        num_workers: DataLoader workers
        seed: controls the train/val/test trajectory split
        channel_axis: see module docstring (True for FNO, False for MLP)
        dtype: tensor dtype of the windowed pairs
    """

    def __init__(
        self,
        trajectories,
        n_ahead: int = 1,
        batch_size: int | None = None,
        val_split: float = 0.2,
        test_split: float = 0.1,
        num_workers: int = 0,
        seed: int = 42,
        channel_axis: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.trajectories = np.asarray(trajectories)
        self.n_ahead = n_ahead
        self.val_split = val_split
        self.test_split = test_split
        self.num_workers = num_workers
        self.seed = seed
        self.channel_axis = channel_axis
        self.dtype = dtype
        self._batch_size = batch_size

    def split_trajectories(self):
        """
        Assign whole trajectories to train/val/test (sets self.train_trajectories,
        self.val_trajectories, self.test_trajectories) without windowing them into
        pairs. setup() calls this first; call it on its own when you only need a
        held-out trajectory (e.g. the UQ initial condition) and not the training pairs.
        """
        n_traj = self.trajectories.shape[0]
        n_test = max(1, int(round(self.test_split * n_traj)))
        n_val = max(1, int(round(self.val_split * n_traj)))
        n_train = n_traj - n_val - n_test
        if n_train < 1:
            raise ValueError(
                f"not enough trajectories ({n_traj}) for the requested "
                f"val_split={self.val_split}, test_split={self.test_split}"
            )

        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(n_traj, generator=g).tolist()
        train_idx = perm[:n_train]
        val_idx = perm[n_train : n_train + n_val]
        test_idx = perm[n_train + n_val :]

        self.train_trajectories = self.trajectories[train_idx]
        self.val_trajectories = self.trajectories[val_idx]
        self.test_trajectories = self.trajectories[test_idx]

    def setup(self, stage=None):
        self.split_trajectories()
        self.train_set = self._build_dataset(self.train_trajectories)
        self.val_set = self._build_dataset(self.val_trajectories)
        self.test_set = self._build_dataset(self.test_trajectories)

        self.batch_size = (
            self._batch_size if self._batch_size is not None
            else choose_batch_size(len(self.train_set))
        )

    def _build_dataset(self, trajectories):
        all_in, all_tgt = [], []
        for traj in trajectories:
            x, y = generate_pairs(traj, n_ahead=self.n_ahead, channel_axis=self.channel_axis)
            all_in.append(x)
            all_tgt.append(y)
        inputs = torch.as_tensor(np.concatenate(all_in, axis=0), dtype=self.dtype)
        targets = torch.as_tensor(np.concatenate(all_tgt, axis=0), dtype=self.dtype)
        return RegressionDataset(inputs, targets)

    def train_dataloader(self):
        return DataLoader(
            self.train_set, batch_size=self.batch_size, shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set, batch_size=self.batch_size, num_workers=self.num_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set, batch_size=self.batch_size, num_workers=self.num_workers,
        )

    def compute_train_stats(self):
        """Scalar (mean, std) over all training inputs."""
        if not hasattr(self, "train_set"):
            self.setup()
        x = self.train_set.inputs
        return x.mean(), x.std()

    def get_held_out_trajectory(self, split="test", index=0):
        """One whole, un-windowed trajectory from the requested split (array [T, *spatial])."""
        if not hasattr(self, "test_trajectories"):
            self.split_trajectories()
        trajectories = {
            "train": self.train_trajectories,
            "val": self.val_trajectories,
            "test": self.test_trajectories,
        }[split]
        return trajectories[index]


# Old name, kept so existing notebooks / subclasses work unchanged.
FNORegressionDataModule = TrajectoryDataModule


class PairSplitDataModule(LightningDataModule):
    """
    The MLP paper's scheme: window trajectories into pairs, then split the
    *pairs* at random (default 70/20/10).

    Args:
        trajectories: array [n_traj, T, *spatial] (n_traj may be 1)
        n_ahead, batch_size, num_workers, channel_axis, dtype: as in TrajectoryDataModule
        val_split, test_split: fraction of *pairs* held out
        seed: controls the random pair split
        held_out_trajectories: optional array [n, T, *spatial] of separate
            trajectories (not used for training) for rollout tests; returned
            by get_held_out_trajectory. Pair splitting leaves no clean
            held-out trajectory of its own, so generate one separately.
    """

    def __init__(
        self,
        trajectories,
        n_ahead: int = 1,
        batch_size: int | None = None,
        val_split: float = 0.2,
        test_split: float = 0.1,
        num_workers: int = 0,
        seed: int = 42,
        channel_axis: bool = False,
        dtype: torch.dtype = torch.float64,
        held_out_trajectories=None,
    ):
        super().__init__()
        self.trajectories = np.asarray(trajectories)
        self.n_ahead = n_ahead
        self.val_split = val_split
        self.test_split = test_split
        self.num_workers = num_workers
        self.seed = seed
        self.channel_axis = channel_axis
        self.dtype = dtype
        self._batch_size = batch_size
        self.held_out_trajectories = (
            None if held_out_trajectories is None else np.asarray(held_out_trajectories)
        )

    def setup(self, stage=None):
        all_in, all_tgt = [], []
        for traj in self.trajectories:
            x, y = generate_pairs(traj, n_ahead=self.n_ahead, channel_axis=self.channel_axis)
            all_in.append(x)
            all_tgt.append(y)
        inputs = torch.as_tensor(np.concatenate(all_in, axis=0), dtype=self.dtype)
        targets = torch.as_tensor(np.concatenate(all_tgt, axis=0), dtype=self.dtype)

        n = inputs.shape[0]
        n_test = int(round(self.test_split * n))
        n_val = int(round(self.val_split * n))
        n_train = n - n_val - n_test
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(n, generator=g)
        idx = {"train": perm[:n_train], "val": perm[n_train:n_train + n_val],
               "test": perm[n_train + n_val:]}
        self.train_set = RegressionDataset(inputs[idx["train"]], targets[idx["train"]])
        self.val_set = RegressionDataset(inputs[idx["val"]], targets[idx["val"]])
        self.test_set = RegressionDataset(inputs[idx["test"]], targets[idx["test"]])

        self.batch_size = (
            self._batch_size if self._batch_size is not None
            else choose_batch_size(len(self.train_set))
        )

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_set, batch_size=self.batch_size, num_workers=self.num_workers)

    def compute_train_stats(self):
        if not hasattr(self, "train_set"):
            self.setup()
        x = self.train_set.inputs
        return x.mean(), x.std()

    def get_held_out_trajectory(self, split="test", index=0):
        if self.held_out_trajectories is None:
            raise ValueError(
                "PairSplitDataModule has no held-out trajectories: pass "
                "held_out_trajectories=... (generated separately) to the constructor."
            )
        return self.held_out_trajectories[index]
