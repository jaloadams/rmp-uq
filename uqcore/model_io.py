# owner: Janice Adams
"""
Checkpoint save/load shared by every system: a save directory holds
desc.txt (human-readable run description), model.ckpt (Lightning checkpoint,
including param_stats_mean/std from the parameter-history buffer) and
stats.pt (anything else, e.g. normalization mean/std).

Moved here from the identical save_fno_model / load_fno_model copies in
systems/lorenz96/ and systems/kolmogorov/sys_utils/model_utils.py (which now
import them from here). Those old names still work. The path builders
(gen_fno_model_path, *_config_key) stay system-specific, since each encodes
its own system's settings into the directory name.
"""

import hashlib
import json
import os
from typing import Optional

import torch



def config_hash(config: dict, n: int = 6) -> str:
    """Short, stable hash of a settings dict (key order doesn't matter; tuples hash
    like lists). Used in model folder names so different training settings never
    share a folder; keep the full dict in desc.txt / run_info.json to decode it."""
    blob = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:n]


def save_model(trainer, stats, desc_nple, save_dir, overwrite=False):
    """
    Save a trained LightningModule checkpoint, a human-readable description,
    and any accompanying stats (e.g. normalization mean/std) into save_dir
    (typically from a system's gen_*_model_path, so it's already config-specific).

    Args:
        trainer: the pl.Trainer used to train the model
        stats: anything picklable via torch.save (e.g. (mean, std) tuple)
        desc_nple: tuple of 'label:value' strings describing the run, e.g.
            ('F:3', 'n_modes:(3,)', 'hidden_channels:8', 'n_layers:2', 'dt:0.01')
        save_dir: directory to save into (created if missing)
        overwrite: bool
    """
    os.makedirs(save_dir, exist_ok=True)
    desc_txt = "Model: " + "; ".join(desc_nple)
    desc_filename = os.path.join(save_dir, "desc.txt")
    model_filename = os.path.join(save_dir, "model.ckpt")
    stats_filename = os.path.join(save_dir, "stats.pt")

    if os.path.exists(desc_filename) and not overwrite:
        print(f"{desc_filename} already exists; pass overwrite=True to replace it.")
        return

    with open(desc_filename, "w") as f:
        f.write(desc_txt)
    trainer.save_checkpoint(model_filename)
    torch.save(stats, stats_filename)
    print(f"Saved:\n  {model_filename}\n  {stats_filename}\n  {desc_filename}")


def load_model(lit_module_class, model, save_dir, dtype: Optional[torch.dtype] = None):
    """
    Load a checkpoint saved by save_model back into a fresh LightningModule.

    Args:
        lit_module_class: the LightningModule class (e.g. RegressionModule)
        model: a freshly-constructed underlying nn.Module (e.g. build_fno(config), build_mlp(...))
        save_dir: must match what was passed to save_model
        dtype: cast the module to this dtype *before* loading the weights.
            Needed for float64 models (the MLP experiments): load_state_dict
            copies into the existing parameters' dtype, so loading float64
            weights into a freshly built float32 module would silently round
            them to float32. None (default) leaves the module as built.

    Returns:
        lit_module: the loaded LightningModule. on_load_checkpoint is called
            so param_stats_mean/param_stats_std land in lit_module._param_stats
            (only the reduced (mean, std) travels inside the checkpoint, not
            the raw per-epoch param_history).
        stats: whatever was saved alongside (e.g. normalization mean/std)
    """
    desc_filename = os.path.join(save_dir, "desc.txt")
    model_filename = os.path.join(save_dir, "model.ckpt")
    stats_filename = os.path.join(save_dir, "stats.pt")

    if not os.path.exists(desc_filename):
        raise FileNotFoundError(f"{desc_filename} not found")

    with open(desc_filename) as f:
        print(f.read())

    # weights_only=False: a Lightning .ckpt is not a plain tensor dump -- it
    # also carries hyper_parameters/optimizer state/etc, some of which (e.g.
    # activation-function globals like torch._C._nn.gelu pulled in via the
    # FNO's config) aren't on PyTorch 2.6+'s weights_only allowlist and make
    # torch.load raise UnpicklingError under the new default. Safe here since
    # save_dir only ever holds checkpoints this same codebase produced.
    stats = torch.load(stats_filename, weights_only=False)
    checkpoint = torch.load(model_filename, map_location="cpu", weights_only=False)
    lit_module = lit_module_class(model=model)
    if dtype is not None:
        lit_module = lit_module.to(dtype)
    # nn.Module.state_dict() normally carries "_metadata" as an attribute on
    # the returned OrderedDict, not as a real entry. Some save/load round
    # trips (seen with a Lightning .ckpt read back under PyTorch 2.6+, and
    # with neuralop models) end up materializing it as an actual dict key
    # instead, which strict load_state_dict rejects. Drop it if present;
    # leave strict=True so any genuine key mismatch still raises.
    state_dict = checkpoint["state_dict"]
    state_dict.pop("_metadata", None)
    lit_module.load_state_dict(state_dict)
    if hasattr(lit_module, "on_load_checkpoint"):
        lit_module.on_load_checkpoint(checkpoint)
    return lit_module, stats


# Old names, kept so existing notebooks work unchanged.
save_fno_model = save_model
load_fno_model = load_model
