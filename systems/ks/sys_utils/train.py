# owner: Janice Adams
"""
Training for the KS MLP, shared by MLP_KS_base_train.ipynb (one run, interactive) and
MLP_KS_train_sweep.ipynb (many runs in parallel processes). Same structure as
systems/lorenz63/sys_utils/train.py.

    from sys_utils import train as tr
    result = tr.train_model(TRAIN_CONFIG, data_mode="trajectories", method="etdrk4")

TRAIN_CONFIG holds everything that defines a run (data size, burn-in and seeds, optimizer,
scheduler, tracked epochs). The model folder name is
    <config_key>_leakyrelu<slope>_train<hash of TRAIN_CONFIG>
so a different setting always gets a different folder.

Schedule: Adam + ReduceLROnPlateau(val_loss). The scheduler is frozen for the last
`freeze_scheduler_last` epochs (set equal to max_tracked_epochs), so every parameter snapshot used
for theta_mean / theta_std is taken at one learning rate. min_lr == lr gives a constant learning
rate (the paper's KS setting: the plateau scheduler can never lower it). The learning rate is
logged every epoch (column lr-Adam in metrics.csv).

Seeds: data_seed fixes the training data and the train/val/test split; train_seed fixes the
weight initialization and the batch order. Vary train_seed for repeat runs on the same data.

probe_training() times a few epochs at the real data size without saving anything (for the
time estimate before a sweep).
"""

import contextlib
import io
import os
import time
from datetime import datetime

import torch
import lightning as pl
from lightning.pytorch.callbacks import Callback, LearningRateMonitor, Timer
from lightning.pytorch.loggers import CSVLogger

from uqcore.lightning_modules import RegressionModule
from uqcore.mlp import build_mlp, count_params
from uqcore.timing import EpochTimer, hardware_info, make_run_info, write_run_info

from . import dataset_utils as du
from . import model_utils as mu
from . import models as md

# Paper KS setup (500,000 pairs, batch 256, 500 epochs, Adam lr 1e-3, constant LR) with the
# Lorenz-63 revision conventions: plateau scheduler available (min_lr == lr -> constant),
# weight decay 0, beta2 0.999, 50 tracked epochs with the scheduler frozen for them.
DEFAULT_TRAIN_CONFIG = dict(
    n_samples=500_000, n_trajectories=100, burn_in=100.0, data_seed=42, train_seed=0,
    batch_size=256, max_epochs=500, max_tracked_epochs=50, freeze_scheduler_last=50,
    lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0,                     # Adam
    factor=0.3, patience=20, threshold=1e-3, min_lr=1e-3, eps=1e-8,    # ReduceLROnPlateau on val_loss
)


class PlateauRegressionModule(RegressionModule):
    """Adam + ReduceLROnPlateau(val_loss), settings from train_config; scheduler frozen for the
    last train_config['freeze_scheduler_last'] epochs. (Same as the Lorenz-63 class.)"""

    def __init__(self, model, train_config, **kwargs):
        super().__init__(model, lr=train_config["lr"],
                         max_tracked_epochs=train_config["max_tracked_epochs"], **kwargs)
        self.train_config = dict(train_config)

    def configure_optimizers(self):
        c = self.train_config
        opt = torch.optim.Adam(self.parameters(), lr=c["lr"], betas=tuple(c["betas"]),
                               weight_decay=c["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=c["factor"], patience=c["patience"],
            threshold=c["threshold"], min_lr=c["min_lr"], eps=c["eps"])
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "monitor": "val_loss", "interval": "epoch"}}

    def lr_scheduler_step(self, scheduler, metric):
        # no learning-rate changes inside the parameter-tracking window
        if self.current_epoch >= self.trainer.max_epochs - self.train_config.get("freeze_scheduler_last", 0):
            return
        scheduler.step(metric)


def model_run_label(train_config, negative_slope=0.01):
    return f"leakyrelu{negative_slope:g}_train{mu.config_hash(train_config)}"


def model_dir(train_config, data_mode="trajectories", method="etdrk4", dt=0.02,
              mlp_config=md.PAPER_MLP_CONFIG, negative_slope=0.01):
    """Model folder for this config (not created)."""
    return mu.gen_model_path(mlp_config, N=md.STATE_DIM, dt=dt, data_mode=data_mode, method=method,
                             run_label=model_run_label(train_config, negative_slope), create=False)


def load_data(c, data_mode="trajectories", method="etdrk4", dt=0.02):
    """Training data for train_config c (generated once, then read from the cache)."""
    return du.load_or_generate_data(data_mode, n_samples=c["n_samples"], dt=dt, seed=c["data_seed"],
                                    n_trajectories=c["n_trajectories"], burn_in=c["burn_in"],
                                    method=method, N=md.STATE_DIM)


def train_model(train_config, data_mode="trajectories", method="etdrk4", dt=0.02,
                mlp_config=md.PAPER_MLP_CONFIG, negative_slope=0.01, overwrite=False,
                num_threads=None, sweep_name=None, quiet=False, return_module=False):
    """
    Train one model and save it (model.ckpt, stats.pt, desc.txt, run_info.json).

    Returns a dict: status ("trained" / "exists"), save_dir, model_run_label and, when trained,
    test_loss, theta_std_mean, final_lr, train_time_s (and lit_module, trainer, dm if return_module).
    If the folder already holds a model and overwrite is False, nothing is trained.
    quiet=True turns off the progress bar / model summary (for parallel sweep workers).
    """
    c = dict(train_config)
    label = model_run_label(c, negative_slope)
    save_dir = model_dir(c, data_mode, method, dt, mlp_config, negative_slope)
    out = dict(model_run_label=label, save_dir=save_dir, min_lr=c["min_lr"], train_seed=c["train_seed"])
    if os.path.exists(os.path.join(save_dir, "model.ckpt")) and not overwrite:
        return dict(out, status="exists")

    if num_threads is not None:
        torch.set_num_threads(num_threads)
    t0 = time.perf_counter()
    data = load_data(c, data_mode, method, dt)
    dm = du.make_datamodule(data, data_mode, batch_size=c["batch_size"], seed=c["data_seed"])

    pl.seed_everything(c["train_seed"])        # weight init + batch order
    model = build_mlp(md.STATE_DIM, negative_slope=negative_slope, **mlp_config)
    lit = PlateauRegressionModule(model, c).to(torch.float64)

    timer = Timer()
    logger = CSVLogger(save_dir=".", name="lightning_logs",
                       version=f"{label}_{datetime.now():%Y%m%d-%H%M%S}")   # unique, safe in parallel
    trainer = pl.Trainer(
        max_epochs=c["max_epochs"], accelerator="cpu", precision="64-true",
        logger=logger, log_every_n_steps=50, enable_checkpointing=False,
        enable_progress_bar=not quiet, enable_model_summary=not quiet,
        callbacks=[timer, EpochTimer(), LearningRateMonitor(logging_interval="epoch")],
    )
    ctx = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    with ctx:
        trainer.fit(lit, datamodule=dm)
        test = trainer.test(lit, datamodule=dm, verbose=not quiet)
    theta_mean, theta_std = lit.compute_recent_param_stats()
    final_lr = trainer.optimizers[0].param_groups[0]["lr"]

    with ctx:
        mu.save_model(
            trainer, stats=(0.0, 1.0),   # identity normalization
            desc_nple=(
                "system:ks", f"N:{md.STATE_DIM}", f"data_mode:{data_mode}", f"method:{method}",
                f"n_samples:{c['n_samples']}", f"dt:{dt:g}",
                f"width:{mlp_config['width']}", f"n_hidden:{mlp_config['n_hidden']}",
                f"negative_slope:{negative_slope:g}", f"epochs:{c['max_epochs']}",
                f"batch_size:{c['batch_size']}", f"max_tracked_epochs:{c['max_tracked_epochs']}",
                "dtype:float64", f"train_config:{c}",
            ),
            save_dir=save_dir, overwrite=overwrite,
        )
    run_info = make_run_info(
        timer=timer, trainer=trainer, accelerator="cpu", precision="64-true",
        model_run_label=label, train_config=c, data_mode=data_mode, method=method, dt=dt,
        mlp_config=mlp_config, sweep_name=sweep_name,
        log_dir=trainer.logger.log_dir, n_params=count_params(model),
        test_loss=float(test[0]["test_loss"]) if test else None,
        theta_std_mean=float(theta_std.mean()), theta_std_max=float(theta_std.max()),
        final_lr=final_lr, train_time_s=time.perf_counter() - t0,
    )
    write_run_info(save_dir, run_info)

    out.update(status="trained", test_loss=run_info["test_loss"], theta_std_mean=run_info["theta_std_mean"],
               final_lr=final_lr, train_time_s=run_info["train_time_s"], log_dir=run_info["log_dir"])
    if return_module:
        out.update(lit_module=lit, trainer=trainer, dm=dm)
    return out


# ---------------------------------------------------------------------------
# Timing probe
# ---------------------------------------------------------------------------

class _EpochTimes(Callback):
    """Wall time of every training epoch (incl. its validation pass), kept in a list."""

    def __init__(self):
        self.times = []

    def on_train_epoch_start(self, trainer, pl_module):
        self._t0 = time.perf_counter()

    def on_train_epoch_end(self, trainer, pl_module):
        self.times.append(time.perf_counter() - self._t0)


def probe_training(train_config, data_mode="trajectories", method="etdrk4", dt=0.02,
                   mlp_config=md.PAPER_MLP_CONFIG, negative_slope=0.01, n_epochs=3,
                   num_threads=None, dm=None):
    """
    Train `n_epochs` epochs at the real data size and batch size, save nothing, and return
    timings: dict(sec_per_epoch (median of epochs after the first), epoch_times, setup_s,
    est_train_h (sec_per_epoch * train_config['max_epochs'] / 3600), num_threads, n_params,
    n_train_batches). Pass a ready DataModule `dm` to skip data loading / windowing (the probe
    then only times training). The data must already be cached or it is generated here.
    """
    c = dict(train_config)
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    t0 = time.perf_counter()
    if dm is None:
        data = load_data(c, data_mode, method, dt)
        dm = du.make_datamodule(data, data_mode, batch_size=c["batch_size"], seed=c["data_seed"])
    setup_s = time.perf_counter() - t0

    pl.seed_everything(c["train_seed"])
    model = build_mlp(md.STATE_DIM, negative_slope=negative_slope, **mlp_config)
    probe_c = dict(c, max_epochs=n_epochs, max_tracked_epochs=min(c["max_tracked_epochs"], n_epochs),
                   freeze_scheduler_last=0)
    lit = PlateauRegressionModule(model, probe_c).to(torch.float64)
    times = _EpochTimes()
    trainer = pl.Trainer(max_epochs=n_epochs, accelerator="cpu", precision="64-true", logger=False,
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, callbacks=[times])
    with contextlib.redirect_stdout(io.StringIO()):
        trainer.fit(lit, datamodule=dm)
    steady = sorted(times.times[1:] or times.times)
    sec = steady[len(steady) // 2]
    return dict(sec_per_epoch=sec, epoch_times=times.times, setup_s=setup_s,
                est_train_h=sec * c["max_epochs"] / 3600, num_threads=torch.get_num_threads(),
                n_params=count_params(model), n_train_batches=trainer.num_training_batches,
                hardware=hardware_info())
