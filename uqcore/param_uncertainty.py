# owner: Janice Adams
"""
Recentering a loaded FNO at its recent-epoch mean parameters.

Where the mean/std themselves come from
-----------------------------------------
Per-epoch parameter tracking lives directly on FNORegressionModule
(lightning_modules.py), mirroring old/legacy_mlp/lightning_mod_regression_modules.py's
DeterministicModel exactly: a bounded ring-buffer `param_history`
(`max_tracked_epochs`, set at construction), `compute_recent_param_stats()`
as a method on the module, and `on_save_checkpoint` / `on_load_checkpoint`
hooks that embed `param_stats_mean` / `param_stats_std` directly inside the
checkpoint dict -- no separate stats file, no raw per-epoch history ever
written to disk. See lightning_modules.py's docstring for the full
rationale.

After loading a checkpoint via a system-specific model_utils.load_fno_model
(e.g. systems/lorenz96/sys_utils/model_utils.py), the recent-epoch (mean,
std) pair is available as `lit_module._param_stats` -- restored by
on_load_checkpoint, since param_history itself is empty again in a fresh
process (only the reduced stats are persisted, not the raw snapshots).

What this file still does
--------------------------
recenter_model_at_recent_mean is the one piece that doesn't belong on
FNORegressionModule itself: overwriting the model's weights with theta_mean
is a UQ-pipeline decision made at analysis time (in a system's
*_generate_mc_data.ipynb / *_run_uq.ipynb notebooks), not something training
should do automatically -- exactly mirroring where the MLP notebook calls
`assign_flat_params(model.model, model_mean)` (in the UQ notebook, after
loading, not during training).

Usage
-----
    lit_module, stats = model_utils.load_fno_model(FNORegressionModule, model, save_dir)
    theta_mean, theta_std = lit_module._param_stats

    recenter_model_at_recent_mean(lit_module, theta_mean)  # theta_bar for Algorithms 1-3

    scaling_factor = 100.0   # tune this separately, as much as you like
    sigma_theta = scaling_factor * theta_std

Scope note
----------
Dimension-agnostic (only touches the flat parameter vector, never the
model's input/output shape) -- shared unchanged across every FNO system in
this project.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from .param_utils import ParamLayout, assign_flat_real_params


def recenter_model_at_recent_mean(
    model: torch.nn.Module,
    theta_mean: Tensor,
    layout: Optional[ParamLayout] = None,
) -> None:
    """
    Overwrite model's parameters in place with theta_mean (from
    FNORegressionModule.compute_recent_param_stats() / lit_module._param_stats) --
    the FNO analogue of the MLP notebook's `assign_flat_params(model.model, model_mean)`.

    Call this once, right after loading a trained checkpoint and before
    computing any Jacobians / running Algorithms 1-3, so theta_bar throughout
    the UQ pipeline is the recent-epoch average rather than the raw
    final-training-step weights (a lightweight SWA-style recentering). Pass
    the same `model` object (and layout, if you're reusing one) that you'll
    use everywhere else downstream -- see uq_jacobians.py's note on always
    using the full LightningModule, not the raw FNO submodule.
    """
    assign_flat_real_params(model, theta_mean, layout=layout)
