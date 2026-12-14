# owner: Janice Adams
"""
Readers for the legacy Colab KS Monte Carlo ensembles (systems/ks/Data/legacy_colab_extras/).

File format (torch.save of one float64 tensor, read here by memory map without loading 5 GB):
    data[t, :, 0]   ground truth (solve_ivp trajectory, index n_start = 0 of data-ks-solve_ivp-NA-0.02-10000)
    data[t, :, 1]   baseline: network rollout from the mean IC (in the MC notebook computed BEFORE the weights
                    were set to the parameter means, so probably the final trained weights, not theta_bar)
    data[t, :, 2:]  the MC samples (theta ~ N(stats mean, (std_strength * stats std)^2), drawn once per member;
                    x0 ~ N(data[0, :, 0], state_std^2 I))
Shape (num_steps + 1, 200, 3002). Convention from old/legacy_mlp/dataset_utils.format_ensemble_data_for.
"""
import os
import struct
import zipfile

import numpy as np

LEGACY_DIR = os.path.join("Data", "legacy_colab_extras")
# The mean initial state of the paper's KS experiments (the 'short' ensemble's ground truth at t = 0), exported so the
# release does not need the multi-GB legacy ensembles. colab_ic() reads it when the ensembles are not present.
INITIAL_STATE_FILE = os.path.join("Data", "ks_initial_state.npy")
ENSEMBLES = {
    "short": "monte-carlo-rollout-0.16216453/data-ks-ensemble-autoregressive-leakyReLU-0.59286361-0.16216453",  # 10 s, 500 steps
    "medium": "monte-carlo-rollout-0.4766912/data-ks-ensemble-autoregressive-leakyReLU-0.59286361-0.40766912",  # 20 s, 1000 steps, state std 0.01
}


def ensemble_path(name, legacy_dir=LEGACY_DIR):
    return os.path.join(legacy_dir, ENSEMBLES[name])


def load_ensemble(path, d=200):
    """Memory-mapped (T, d, n_cols) float64 array of a legacy ensemble file (no copy)."""
    z = zipfile.ZipFile(path)
    entries = [i for i in z.infolist() if i.filename.endswith("/data/0")]
    if len(entries) != 1 or entries[0].compress_type != 0:
        raise ValueError(f"unexpected file layout in {path}")
    zi = entries[0]
    with open(path, "rb") as fh:
        fh.seek(zi.header_offset)
        h = fh.read(30)
        n, e = struct.unpack("<HH", h[26:30])
        off = zi.header_offset + 30 + n + e
    n_el = zi.file_size // 8
    # shape (T, d, n_cols) with T * d * n_cols = n_el; T and n_cols from the stored pickle
    import io
    import pickletools
    shape = None
    # read the shape tuple (T, d, n_cols) from the stored pickle: three consecutive ints with d in the middle
    pkl = z.read([i.filename for i in z.infolist() if i.filename.endswith("data.pkl")][0])
    ints = [arg for op, arg, _ in pickletools.genops(io.BytesIO(pkl)) if op.name in ("BININT", "BININT1", "BININT2")]
    for k in range(len(ints) - 2):
        if ints[k + 1] == d and ints[k] * d * ints[k + 2] == n_el:
            shape = (ints[k], d, ints[k + 2])
            break
    if shape is None:
        raise ValueError(f"could not read the tensor shape of {path}")
    return np.memmap(path, dtype="<f8", mode="r", offset=off, shape=shape)


def colab_ic(prefer=("short", "medium"), legacy_dir=LEGACY_DIR, verbose=True):
    """
    Mean initial condition of the legacy ensembles (ground truth column at t = 0), from the first available file
    in `prefer`. If several are available, also reports the largest difference between their ICs.
    Returns (x0 as a float64 numpy array (200,), name of the file used).
    """
    found = {k: ensemble_path(k, legacy_dir) for k in prefer if os.path.exists(ensemble_path(k, legacy_dir))}
    if not found and os.path.exists(INITIAL_STATE_FILE):
        x0 = np.load(INITIAL_STATE_FILE)
        if verbose:
            print(f"IC from {INITIAL_STATE_FILE} (exported from the 'short' ensemble): norm {np.linalg.norm(x0):.4f}")
        return x0, "short"
    if not found:
        raise FileNotFoundError(f"none of {prefer} found in {legacy_dir}")
    ics = {k: np.array(load_ensemble(p)[0, :, 0]) for k, p in found.items()}
    used = next(k for k in prefer if k in ics)
    if verbose:
        msg = f"IC from the '{used}' ensemble (ground truth at t = 0): norm {np.linalg.norm(ics[used]):.4f}"
        others = [k for k in ics if k != used]
        if others:
            msg += "; max |difference| to " + ", ".join(f"'{k}': {np.abs(ics[k] - ics[used]).max():.2e}" for k in others)
        print(msg)
    return ics[used], used
