"""
Wall-time and hardware logging shared by the training / MC / UQ notebooks.

    from uqcore.timing import EpochTimer, make_run_info, write_run_info

    timer = lightning.pytorch.callbacks.Timer()
    trainer = pl.Trainer(..., callbacks=[timer, EpochTimer()])
    trainer.fit(...); trainer.test(...)
    info = make_run_info(timer=timer, trainer=trainer, accelerator="cpu", precision="64-true")
    write_run_info(save_dir, info)        # -> <save_dir>/run_info.json

For runs that aren't Lightning (MC, Algorithm 3), time with time.perf_counter()
and pass the numbers as extra keyword arguments to make_run_info().
"""

import json
import os
import platform
import subprocess
import time
from datetime import datetime

import torch
from lightning.pytorch.callbacks import Callback


class EpochTimer(Callback):
    """Logs the wall time of each training epoch (including its validation pass)
    as `epoch_time_s`, so it lands in the CSVLogger's metrics.csv."""

    def on_train_epoch_start(self, trainer, pl_module):
        self._t0 = time.perf_counter()

    def on_train_epoch_end(self, trainer, pl_module):
        pl_module.log("epoch_time_s", time.perf_counter() - self._t0)


def _cpu_name():
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def hardware_info():
    """Machine / software details for reporting (R3.8) and comparing timings."""
    return {
        "machine": platform.node(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }


def make_run_info(timer=None, trainer=None, **extra):
    """Dict with timestamp, hardware, Lightning Timer totals (seconds) and any extra fields."""
    info = {"timestamp": datetime.now().isoformat(timespec="seconds")}
    if timer is not None:
        for stage in ("train", "validate", "test"):
            info[f"{stage}_time_s"] = timer.time_elapsed(stage)
    if trainer is not None:
        info["epochs_run"] = trainer.current_epoch
    info.update(hardware_info())
    info.update(extra)
    return info


def write_run_info(save_dir, info, filename="run_info.json"):
    """Write `info` as JSON into save_dir; returns the path."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    return path
