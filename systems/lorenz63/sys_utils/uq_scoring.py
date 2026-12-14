# owner: Janice Adams
"""
Scoring UQ runs against their Monte Carlo references (metrics from uqcore.uq_metrics), used by
MLP_Lorenz63_uq_metrics.ipynb.

    reference_cache(ref_folder)   reference moments (all samples) + a fixed 2,000-sample subsample per
                                  step, cached as Data/UQ metrics/ref_cache/<ref>.npz (loading a 10^5
                                  reference once instead of in every scoring job)
    score_run(folder)             metrics over time for one UQ run -> <run folder>/metrics.csv
                                  and metrics_info.json (window averages); skipped if up to date
    score_samples(...)            the same metrics for an MC sample set (noise floor / MC with N samples)

Which reference a UQ run is scored against: the MC run with the same model, x0, alpha, state std
and horizon, seed MC["seed_ref"], with S = MC["S_ref"] at alpha = ALPHA and MC["S_alpha"] otherwise.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from uqcore import uq_metrics as um
from uqcore import uq_monte_carlo as uqmc

from . import revision_config as rc

# One folder per model, so summary.csv / baselines.csv of different models never mix. The old model's
# scores (all runs before 2026-11-30) stay in the top-level folder.
METRICS_DIR = ("Data/UQ metrics" if rc.MODEL_DIR == rc.MODEL_NEW
               else os.path.join("Data/UQ metrics", rc.model_tag(rc.MODEL_DIR)))
SCORE_VERSION = 1
SCORE = dict(moment_every=5, dist_every=10, n_ref_sub=2000, n_pred=2000, n_w2=1000, seed=0)
WINDOWS = {"growth (t<=2)": (0.0, 2.0), "late (t>2)": (2.0 + 1e-9, 1e9), "to T_p": (0.0, rc.T_PRED)}
KEY_METRICS = ["mean_err", "std_err", "wcov_err", "w2", "energy", "ce", "cov95", "lobe_abs_err"]


def reference_settings(s):
    S = rc.MC["S_ref"] if s["alpha"] == rc.ALPHA else rc.MC["S_alpha"]
    return rc.mc_settings(s["x0_name"], alpha=s["alpha"], S=S, seed=rc.MC["seed_ref"], n_steps=s["n_steps"],
                          state_std=s["state_std"], model_dir=s["model_dir"], theta=s["theta"])


def reference_cache(ref_folder, rebuild=False):
    """dict(mu (T, d), cov (T, d, d), sub (T, n_ref_sub, d)) for an MC reference, cached."""
    os.makedirs(os.path.join(METRICS_DIR, "ref_cache"), exist_ok=True)
    path = os.path.join(METRICS_DIR, "ref_cache", os.path.basename(os.path.normpath(ref_folder)) + ".npz")
    if os.path.exists(path) and not rebuild:
        z = np.load(path)
        return dict(mu=z["mu"], cov=z["cov"], sub=z["sub"])
    x, _ = uqmc.load_mc_rollout(ref_folder)
    x = x.numpy()
    mu, cov = um.reference_moments(x)
    idx = np.random.default_rng(SCORE["seed"]).permutation(x.shape[1])[:SCORE["n_ref_sub"]]
    sub = np.ascontiguousarray(x[:, idx])
    np.savez(path, mu=mu, cov=cov, sub=sub)
    return dict(mu=mu, cov=cov, sub=sub)


def _safe_evaluate(pred, mu_r, cov_r, sub, rng, full):
    try:
        mu, cov = um.moments(pred)
        if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
            return dict(nonfinite=1.0)
        r = um.evaluate(pred, mu_r, cov_r, sub if full else None, rng, n_pred=SCORE["n_pred"],
                        n_w2=SCORE["n_w2"], distances=full, calib=full)
        if full:
            r["lobe_abs_err"] = abs(r["lobe"] - r["lobe_ref"])
        return r
    except Exception as e:                                     # e.g. a degenerate covariance
        return dict(error=repr(e)[:200])


def _score_predictions(pred_at, n_t, ref, rng):
    rows = []
    for t in range(0, n_t, SCORE["moment_every"]):
        full = t % SCORE["dist_every"] == 0
        r = _safe_evaluate(pred_at(t), ref["mu"][t], ref["cov"][t], ref["sub"][t], rng, full)
        rows.append(dict(step=t, t=t * rc.DT, **r))
    return pd.DataFrame(rows)


def window_summary(df):
    out = {}
    for m in KEY_METRICS:
        if m in df:
            for w, v in um.window_means(df[m].to_numpy(dtype=float), df["t"].to_numpy(), WINDOWS).items():
                out[f"{m} | {w}"] = v
    return out


def score_run(folder, overwrite=False):
    """Score one saved UQ run; writes metrics.csv and metrics_info.json into its folder."""
    info_path = os.path.join(folder, "metrics_info.json")
    if os.path.exists(info_path) and not overwrite:
        with open(info_path) as f:
            mi = json.load(f)
        if mi.get("score_version") == SCORE_VERSION and mi.get("score") == SCORE:
            return dict(status="exists", folder=folder)
    t0 = time.perf_counter()
    roll = torch.load(os.path.join(folder, "rollout.pt"), weights_only=False)
    s = roll["settings"]
    ref_folder = rc.mc_dir(reference_settings(s))
    if not rc.run_exists(ref_folder):
        return dict(status="no reference", folder=folder, reference=ref_folder)
    ref = reference_cache(ref_folder)
    n_t = min(len(roll["mu_hist"]), ref["mu"].shape[0])
    if s["method"] == "alg1":
        mu_h, S_h = roll["mu_hist"].numpy(), roll["Sigma_hist"].numpy()
        pred_at = lambda t: um.Gaussian(mu_h[t], S_h[t])
    else:
        X, C = roll["samples_hist"].numpy(), roll["local_cov_hist"].numpy()
        pred_at = lambda t: um.Mixture(X[t], C[t])
    df = _score_predictions(pred_at, n_t, ref, np.random.default_rng(SCORE["seed"] + s["seed"]))
    df.to_csv(os.path.join(folder, "metrics.csv"), index=False)
    summary = window_summary(df)
    with open(info_path, "w") as f:
        json.dump(dict(score_version=SCORE_VERSION, score=SCORE, reference=ref_folder, windows=summary,
                       seconds=time.perf_counter() - t0), f, indent=2)
    return dict(status="scored", folder=folder, seconds=time.perf_counter() - t0)


def score_samples(x_hist, ref, label, seed=0):
    """Metrics over time for a sample set x_hist (T, N, d) (MC with N samples)."""
    df = _score_predictions(lambda t: um.Samples(x_hist[t]), min(len(x_hist), ref["mu"].shape[0]), ref,
                            np.random.default_rng(seed))
    df["label"] = label
    return df


def score_oracle(ref):
    """Metrics over time for the moment-matched Gaussian N(mu_ref, cov_ref)."""
    df = _score_predictions(lambda t: um.Gaussian(ref["mu"][t], ref["cov"][t]), ref["mu"].shape[0], ref,
                            np.random.default_rng(SCORE["seed"]))
    df["label"] = "Gaussian oracle"
    return df
