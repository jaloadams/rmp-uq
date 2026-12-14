# owner: Janice Adams
"""
Hash-named run folders and a lookup over them (MC references, UQ rollouts, ...).

Each run gets a folder <base_dir>/<readable prefix>_<hash of its settings>/ holding its data and
a run_info.json with the full settings (under "settings") plus timings / hardware / diagnostics.
Runs are found by reading run_info.json files (find_runs), not by rebuilding folder names, so
the naming scheme can change without breaking lookups.

    settings = dict(kind="mc", x0_name="A", alpha=100.0, ...)
    folder = run_dir(base_dir, prefix="mc_A_a100", settings=settings)
    ...
    df = find_runs(base_dir, kind="mc", x0_name="A")      # DataFrame, one row per run
"""

import glob
import json
import os

import pandas as pd

from .model_io import config_hash


def run_dir(base_dir, prefix, settings, n=8):
    """Folder for a run: <base_dir>/<prefix>_<hash(settings)> (not created)."""
    return os.path.join(base_dir, f"{prefix}_{config_hash(settings, n=n)}")


def run_exists(folder, marker="run_info.json"):
    return os.path.exists(os.path.join(folder, marker))


def find_runs(base_dir, **filters):
    """
    DataFrame of every run under base_dir that has a run_info.json: one row per run, columns =
    its settings (flattened) + 'folder' + top-level scalar fields of run_info.json. Keyword
    filters keep rows whose setting equals the given value, e.g. find_runs(d, kind="mc", seed=1).
    """
    rows = []
    for p in sorted(glob.glob(os.path.join(base_dir, "*", "run_info.json"))):
        with open(p) as f:
            info = json.load(f)
        row = {"folder": os.path.dirname(p)}
        row.update({k: v for k, v in info.items() if k != "settings" and not isinstance(v, (dict, list))})
        row.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in info.get("settings", {}).items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    for k, v in filters.items():
        if df.empty or k not in df:
            return df.iloc[0:0]
        df = df[df[k].apply(lambda x: x == v or (isinstance(v, (list, tuple)) and x == tuple(v)))]
    return df.reset_index(drop=True)
