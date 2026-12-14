# owner: Janice Adams
"""
Minimal deterministic-regression LightningModule for an FNO time-stepper.

Relative to old/legacy_mlp/lightning_mod_regression_modules.py::DeterministicModel
/ DeterministicRegression: those build on `lightning_uq_box` for metrics and
backbone freezing, neither of which this module carries over (not needed to
train a model this small).

Per-epoch parameter-history tracking, however, IS carried over -- ported
directly from old/legacy_mlp/lightning_mod_regression_modules.py's
DeterministicModel:

  - `max_tracked_epochs` (constructor arg, default 20) bounds a ring-buffer
    `self.param_history`: on_train_epoch_end appends a flattened parameter
    snapshot and pops the oldest one off once the buffer exceeds
    max_tracked_epochs. The raw per-epoch history is never written to disk --
    only ever held in memory during training.
  - `compute_recent_param_stats(n=None)` reduces the (already-bounded)
    `param_history` to per-parameter (mean, std) -- defaults `n` to
    `max_tracked_epochs`, i.e. the whole buffer.
  - `on_save_checkpoint` / `on_load_checkpoint` embed/restore
    `param_stats_mean` / `param_stats_std` directly inside the checkpoint
    dict (as `self._param_stats`), so no separate stats file is needed --
    they ride along with model.ckpt automatically, the same as the MLP code.

One adaptation for the FNO: parameters aren't all real. MLP's version
flattens with a plain `torch.cat([p.detach().flatten().cpu() for p in
self.model.parameters()])`; here we use param_utils.flatten_params_real,
which splits each complex64 spectral-conv weight into separate real/imag
entries first (see param_utils.py's docstring for why that's exactly right,
not an approximation). We also snapshot `self` (the full LightningModule),
not `self.model` (the raw FNO submodule) -- see uq_jacobians.py's note on why
that consistency matters once these snapshots feed into the UQ pipeline.

MLP systems use this same module (alias RegressionModule): wrap an
uqcore.mlp.MLP instead of an FNO, call .to(torch.float64) (or train with
precision="64-true"), and pass state_shape=(d,) to rollout().

Scope note
----------
Training/logging/checkpointing here never look at the state's spatial shape
(a 1D Lorenz-96 ring, a 2D field, etc.) -- the model itself owns that. The one
place shape matters is `rollout()`, which accepts an explicit `state_shape`
(defaulting to (1, -1): single channel, spatial size inferred, matching every
call site in this project so far) so the same module works unchanged across
1D and 2D FNOs.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from lightning import LightningModule
from torch import Tensor

from .param_utils import ParamLayout, build_param_layout, flatten_params_real


class FNORegressionModule(LightningModule):
    input_key = "input"
    target_key = "target"

    def __init__(self, model: nn.Module, lr: float = 1e-3, input_mean=0.0,
                 input_std=1.0, loss_fn: nn.Module | None = None,
                 max_tracked_epochs: int = 20):
        """
        Args:
            model: the underlying FNO (e.g. from a system's models.build_fno)
            lr: Adam learning rate
            input_mean, input_std: scalars (or 0-d tensors) used to
                normalize the network's input and denormalize its output.
                Since input and target are the same physical variable at
                different times, one shared (mean, std) is used for both --
                get these from a DataModule's compute_train_stats().
                Defaults to an identity transform (0.0, 1.0) -- see the note
                in FNO_Lorenz96_demo.ipynb's Model section for why this
                project trains on raw, unnormalized data by default.
            loss_fn: defaults to MSELoss, computed in physical (denormalized)
                units so it's directly comparable to trajectory error.
            max_tracked_epochs: number of most-recent epochs' parameter
                snapshots to keep in memory (see compute_recent_param_stats).
                This is the FNO analogue of old/legacy_mlp's DeterministicModel
                constructor arg of the same name.
        """
        super().__init__()
        self.model = model
        self.lr = lr
        self.loss_fn = loss_fn if loss_fn is not None else nn.MSELoss()
        self.max_tracked_epochs = max_tracked_epochs
        self.param_history: list[Tensor] = []
        self._param_layout: Optional[ParamLayout] = None
        self._param_stats: Tuple[Optional[Tensor], Optional[Tensor]] = (None, None)
        self.save_hyperparameters(ignore=["model", "loss_fn"])

        # buffers (not Parameters) so they move with .to(device) and are
        # saved/restored automatically via the LightningModule checkpoint
        self.register_buffer("input_mean", torch.as_tensor(input_mean, dtype=torch.float32))
        self.register_buffer("input_std", torch.as_tensor(input_std, dtype=torch.float32))

    def normalize(self, x):
        return (x - self.input_mean) / self.input_std

    def denormalize(self, x):
        return x * self.input_std + self.input_mean

    def forward(self, x):
        return self.denormalize(self.model(self.normalize(x)))

    def training_step(self, batch, batch_idx):
        out = self.forward(batch[self.input_key])
        loss = self.loss_fn(out, batch[self.target_key])
        self.log("train_loss", loss, batch_size=batch[self.input_key].shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        out = self.forward(batch[self.input_key])
        loss = self.loss_fn(out, batch[self.target_key])
        self.log("val_loss", loss, batch_size=batch[self.input_key].shape[0])
        return loss

    def test_step(self, batch, batch_idx):
        out = self.forward(batch[self.input_key])
        loss = self.loss_fn(out, batch[self.target_key])
        self.log("test_loss", loss, batch_size=batch[self.input_key].shape[0])
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    # -------------------------------------------------------------------
    # Per-epoch parameter-history tracking (ported from old/legacy_mlp's
    # DeterministicModel -- see module docstring)
    # -------------------------------------------------------------------

    def on_train_epoch_end(self) -> None:
        """Store a flattened parameter snapshot, bounded to the last
        max_tracked_epochs epochs (oldest dropped once over budget)."""
        if self._param_layout is None:
            self._param_layout = build_param_layout(self)
        with torch.no_grad():
            flat_params = flatten_params_real(self, layout=self._param_layout).cpu()
        self.param_history.append(flat_params)
        if len(self.param_history) > self.max_tracked_epochs:
            self.param_history.pop(0)

    def compute_recent_param_stats(self, n: Optional[int] = None) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """
        Per-real-parameter mean and std over the last n snapshots in
        param_history (defaults to the whole buffer, i.e. n=max_tracked_epochs).

        Returns (None, None) if called before any epoch has completed. Note
        this only works while param_history is actually populated (i.e.
        during/right after the training run that produced it) -- after
        reloading a checkpoint in a fresh process, param_history is empty
        again; use self._param_stats (restored by on_load_checkpoint) instead.
        """
        if n is None:
            n = self.max_tracked_epochs
        if len(self.param_history) == 0:
            return None, None

        recent = self.param_history[-n:]
        stacked = torch.stack(recent, dim=0)   # (n, num_real_params)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0)
        return mean, std

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        mean, std = self.compute_recent_param_stats()
        if mean is not None:
            checkpoint["param_stats_mean"] = mean
            checkpoint["param_stats_std"] = std

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if "param_stats_mean" in checkpoint:
            self._param_stats = (
                checkpoint["param_stats_mean"],
                checkpoint["param_stats_std"],
            )

    @torch.no_grad()
    def rollout(self, x0, n_steps: int, state_shape: Optional[Tuple[int, ...]] = None):
        """
        Autoregressive rollout: feed the model's own prediction back in as the
        next input, n_steps times, starting from x0. This is the real test of
        a time-stepper -- one-step loss can look great and still diverge fast
        once you feed predictions back into themselves.

        Args:
            x0: array/tensor, flattened initial state (numel must match
                state_shape's product)
            n_steps: int, number of steps to roll out
            state_shape: shape to reshape x0 into before feeding the model,
                excluding the batch dim -- e.g. (1, N) for a 1D field with
                N nodes, (1, H, W) for a 2D field. Defaults to (1, -1)
                (single channel, spatial size inferred from x0's length),
                which matches every call site in this project so far
                (Lorenz-96, 1D) -- pass an explicit shape for anything with
                more than one spatial axis.

        Returns:
            traj: tensor [n_steps + 1, d] (d = state_shape's product),
                including x0 as the first row
        """
        was_training = self.training
        self.eval()

        if state_shape is None:
            state_shape = (1, -1)
        # dtype follows the module (float32 for the FNOs, float64 for the
        # MLP experiments); input_mean is a real buffer, so it's a safe probe
        # even when some parameters are complex.
        x = torch.as_tensor(x0, dtype=self.input_mean.dtype).reshape(1, *state_shape)
        traj = [x.reshape(-1)]
        for _ in range(n_steps):
            x = self.forward(x)
            traj.append(x.reshape(-1))

        if was_training:
            self.train()
        return torch.stack(traj, dim=0)


# Model-agnostic name: the same module trains the FNOs and the MLPs.
RegressionModule = FNORegressionModule
