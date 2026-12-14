# owner: Janice Adams
"""
Training for the Lorenz-63 MLP, shared by MLP_Lorenz63_base_train.ipynb (one run, interactive)
and MLP_Lorenz63_train_sweep.ipynb (many runs in parallel processes).

    from sys_utils import train as tr
    result = tr.train_model(TRAIN_CONFIG, data_mode="original")

TRAIN_CONFIG holds everything that defines a run (data size and seeds, optimizer, scheduler,
tracked epochs). The model folder name is
    <config_key>_leakyrelu<slope>_train<hash of TRAIN_CONFIG>
so a different setting always gets a different folder.

Schedule: Adam + ReduceLROnPlateau(val_loss). The scheduler is frozen for the last
`freeze_scheduler_last` epochs (set equal to max_tracked_epochs), so every parameter snapshot used
for theta_mean / theta_std is taken at one learning rate. The learning rate is logged every epoch
(column lr-Adam in metrics.csv).

Seeds: data_seed fixes the training data and the train/val/test split; train_seed fixes the
weight initialization and the batch order. Vary train_seed for repeat runs on the same data.
"""

import contextlib
import io
import os
import time
from datetime import datetime

import torch
import lightning as pl
from lightning.pytorch.callbacks import LearningRateMonitor, Timer
from lightning.pytorch.loggers import CSVLogger

from uqcore.lightning_modules import RegressionModule
from uqcore.mlp import build_mlp, count_params
from uqcore.timing import EpochTimer, make_run_info, write_run_info

from . import dataset_utils as du
from . import model_utils as mu
from . import models as md

# the original Colab / paper optimizer and scheduler settings (except beta2 = 0.999), 1000 epochs,
# 50 tracked epochs
DEFAULT_TRAIN_CONFIG = dict(
    n_samples=100_000, n_trajectories=100, data_seed=42, train_seed=42,
    batch_size=1024, max_epochs=1000, max_tracked_epochs=50, freeze_scheduler_last=50,
    lr=5e-4, betas=(0.9, 0.999), weight_decay=3e-6,                    # Adam
    factor=0.3, patience=20, threshold=1e-3, min_lr=1e-7, eps=1e-8,    # ReduceLROnPlateau on val_loss
)


class PlateauRegressionModule(RegressionModule):
    """Adam + ReduceLROnPlateau(val_loss), settings from train_config; scheduler frozen for the
    last train_config['freeze_scheduler_last'] epochs."""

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


def model_dir(train_config, data_mode="original", dt=0.01, mlp_config=md.PAPER_MLP_CONFIG,
              negative_slope=0.01):
    """Model folder for this config (not created)."""
    return mu.gen_model_path(mlp_config, dt=dt, data_mode=data_mode,
                             run_label=model_run_label(train_config, negative_slope), create=False)


def train_model(train_config, data_mode="original", dt=0.01, mlp_config=md.PAPER_MLP_CONFIG,
                negative_slope=0.01, overwrite=False, num_threads=None, sweep_name=None,
                quiet=False, return_module=False):
    """
    Train one model and save it (model.ckpt, stats.pt, desc.txt, run_info.json).

    Returns a dict: status ("trained" / "exists"), save_dir, model_run_label and, when trained,
    test_loss, theta_std_mean, final_lr, train_time_s (and lit_module, trainer, dm if return_module).
    If the folder already holds a model and overwrite is False, nothing is trained.
    quiet=True turns off the progress bar / model summary (for parallel sweep workers).
    """
    c = dict(train_config)
    label = model_run_label(c, negative_slope)
    save_dir = model_dir(c, data_mode, dt, mlp_config, negative_slope)
    out = dict(model_run_label=label, save_dir=save_dir, min_lr=c["min_lr"], train_seed=c["train_seed"])
    if os.path.exists(os.path.join(save_dir, "model.ckpt")) and not overwrite:
        return dict(out, status="exists")

    if num_threads is not None:
        torch.set_num_threads(num_threads)
    t0 = time.perf_counter()
    data = du.load_or_generate_data(data_mode, n_samples=c["n_samples"], dt=dt, seed=c["data_seed"],
                                    n_trajectories=c["n_trajectories"])
    dm = du.make_datamodule(data, data_mode, batch_size=c["batch_size"], seed=c["data_seed"])

    pl.seed_everything(c["train_seed"])        # weight init + batch order
    model = build_mlp(md.STATE_DIM, negative_slope=negative_slope, **mlp_config)
    lit = PlateauRegressionModule(model, c).to(torch.float64)

    timer = Timer()
    logger = CSVLogger(save_dir=".", name="lightning_logs",
                       version=f"{label}_{datetime.now():%Y%m%d-%H%M%S}")   # unique, safe in parallel
    trainer = pl.Trainer(
        max_epochs=c["max_epochs"], accelerator="cpu", precision="64-true",
        logger=logger, log_every_n_steps=10, enable_checkpointing=False,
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
                "system:lorenz63", f"data_mode:{data_mode}", f"n_samples:{c['n_samples']}", f"dt:{dt:g}",
                f"width:{mlp_config['width']}", f"n_hidden:{mlp_config['n_hidden']}",
                f"negative_slope:{negative_slope:g}", f"epochs:{c['max_epochs']}",
                f"batch_size:{c['batch_size']}", f"max_tracked_epochs:{c['max_tracked_epochs']}",
                "dtype:float64", f"train_config:{c}",
            ),
            save_dir=save_dir, overwrite=overwrite,
        )
    run_info = make_run_info(
        timer=timer, trainer=trainer, accelerator="cpu", precision="64-true",
        model_run_label=label, train_config=c, data_mode=data_mode, sweep_name=sweep_name,
        log_dir=trainer.logger.log_dir, n_params=count_params(model),
        test_loss=float(test[0]["test_loss"]) if test else None,
        theta_std_mean=float(theta_std.mean()), theta_std_max=float(theta_std.max()),
        final_lr=final_lr,
    )
    write_run_info(save_dir, run_info)

    out.update(status="trained", test_loss=run_info["test_loss"], theta_std_mean=run_info["theta_std_mean"],
               final_lr=final_lr, train_time_s=time.perf_counter() - t0, log_dir=run_info["log_dir"])
    if return_module:
        out.update(lit_module=lit, trainer=trainer, dm=dm)
    return out
