# owner: Janice Adams
"""
One UQ run (Algorithm 1, Algorithm 3, or an ablation variant) from a settings dict built by
revision_config.uq_settings, saved to revision_config.uq_dir(settings):

    rollout.pt     mu_hist (T+1, d), Sigma_hist (T+1, d, d)   mixture mean / total covariance
                   samples_hist (T+1, M, d)                    particle means
                   local_cov_hist (T+1, M, d, d)               per-particle local covariances
                   crosscov_mean_hist [(step, (d, p))]          algorithm's Cov(x_t, theta), every 10 steps
                   linerr_eps_hist (T, M)                      predicted per-particle variance error eps
                                                               (only runs with resample_rule='linerr' or track_linerr)
                   coh_eps_hist, coh_slog_hist (T, M)          per-particle cross-covariance error of the local
                                                               covariances, |max| and mean log ratio (only track_coh runs)
                   diag_hist [dict per step]                    resampling / covariance / linearization diagnostics
    run_info.json  settings, wall time (total, per step), hardware   (written last: marks the run complete)

Used by MLP_Lorenz63_run_uq_sweeps.ipynb, in parallel worker processes (hence a module function).
"""

import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from uqcore import uq_propagation as uqp
from uqcore import uq_monte_carlo as uqmc
from uqcore.timing import hardware_info

from . import revision_config as rc

UQ_SEED_STREAM = 2           # x0 particles: uqmc.sample_blocks(..., stream=2), distinct from the MC draws


def run_uq(settings, num_threads=None, jacobian_backend="loop", overwrite=False, n_steps=None,
           save=True, diagnostics=True):
    """
    Run and save one UQ run. Returns a small summary dict. n_steps overrides the horizon (for timing
    probes; the result is then not saved). jacobian_backend changes how Jacobians are computed, not
    the result, so it isn't part of the settings.
    """
    s = settings
    folder = rc.uq_dir(s)
    if save and n_steps is None and rc.run_exists(folder) and not overwrite:
        return dict(status="exists", folder=folder)
    if num_threads is not None:
        torch.set_num_threads(num_threads)
    steps = s["n_steps"] if n_steps is None else int(n_steps)
    save = save and n_steps is None

    lit, theta_mean, theta_std, layout = rc.load_model(s["model_dir"], s["theta"])
    sigma = rc.sigma_theta(theta_std, s["alpha"])
    x0m = torch.tensor(s["x0"], dtype=torch.float64)
    std0 = s["state_std"] * torch.ones(rc.D, dtype=torch.float64)

    common = dict(model=lit, sigma_theta=sigma, n_steps=steps, out_dim=rc.D, state_shape=rc.STATE_SHAPE,
                  layout=layout, propagate_fn=uqp.propagate_full_gaussian,
                  propagation_mode=uqp.PROPAGATION_MODE_FULL_GAUSSIAN, jacobian_backend=jacobian_backend,
                  keep_resume_state=False, store_local_cov_hist=True,
                  extra_diagnostics=diagnostics, crosscov_mean_every=10 if diagnostics else 0,
                  linearization_check_every=5 if diagnostics else 0)
    t0 = time.perf_counter()
    if s["method"] == "alg1":
        state = uqp.linearized_rollout(x0_particles=x0m.unsqueeze(0), n_local_samples=1,
                                       Sigma_x_init=torch.diag(std0 ** 2).unsqueeze(0), resample_every=0,
                                       seed=s["seed"], **common)
    else:
        x0p = uqmc.sample_blocks(x0m, std0, 0, s["M"], s["seed"], stream=UQ_SEED_STREAM)
        state = uqp.linearized_rollout(x0_particles=x0p, n_local_samples=s["L"],
                                       resample_every=s["resample_every"],
                                       crosscov_reset_every=s["crosscov_reset_every"],
                                       cov_reset_every=s["cov_reset_every"],
                                       neglect_crosscov=s["neglect_crosscov"], seed=s["seed"],
                                       resample_rule=s.get("resample_rule", "fixed"),
                                       **({"resample_steps": tuple(int(r) for r in s["resample_steps"])}
                                          if s.get("resample_rule") == "steps" else {}),
                                       linerr_track=bool(s.get("track_linerr", False)),
                                       linerr_tol=s.get("linerr_tol", rc.LINERR["tol"]),
                                       linerr_quantile=s.get("linerr_quantile", rc.LINERR["quantile"]),
                                       linerr_measure=s.get("linerr_measure", "coord"),
                                       coh_track=bool(s.get("track_coh", False)),
                                       coh_measure=bool(s.get("track_coh", False)), coh_window_max=0,
                                       **common)
    wall = time.perf_counter() - t0
    step_s = np.array([d_["step_seconds"] for d_ in state["diag_hist"]])
    summary = dict(status="done", folder=folder, wall_time_s=wall, step_seconds_mean=float(step_s.mean()),
                   n_steps_run=steps, M=s["M"], jacobian_backend=jacobian_backend)
    if not save:
        return summary

    mu_hist, Sigma_hist, samples_hist = uqp.finalize_rollout_state(state)
    ex = state.get("extras", {})
    os.makedirs(folder, exist_ok=True)
    torch.save(dict(mu_hist=mu_hist, Sigma_hist=Sigma_hist, samples_hist=samples_hist,
                    local_cov_hist=torch.stack(ex["local_cov_hist"]) if "local_cov_hist" in ex else None,
                    crosscov_mean_hist=ex.get("crosscov_mean_hist"), diag_hist=state["diag_hist"],
                    **({"linerr_eps_hist": torch.stack(ex["linerr_eps_hist"])} if ex.get("linerr_eps_hist") else {}),
                    **({f"linerr_eps_{k}_hist": torch.stack(ex[f"linerr_eps_{k}_hist"]) for k in ("coord", "trace")}
                       if ex.get("linerr_eps_trace_hist") else {}),
                    **({"coh_eps_hist": torch.stack(ex["coh_eps_hist"]), "coh_slog_hist": torch.stack(ex["coh_slog_hist"])}
                       if ex.get("coh_eps_hist") else {}),
                    settings=s), os.path.join(folder, "rollout.pt"))
    n_res = sum(1 for d_ in state["diag_hist"] if d_.get("resampled"))
    info = dict(settings=s, timestamp=datetime.now().isoformat(timespec="seconds"), wall_time_s=wall,
                step_seconds_mean=float(step_s.mean()), step_seconds_total=float(step_s.sum()),
                n_resamplings=n_res, jacobian_backend=jacobian_backend,
                theta_std_mean=float(theta_std.mean()), sigma_theta_mean=float(sigma.mean()),
                **hardware_info())
    with open(os.path.join(folder, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return summary


def load_uq_run(folder):
    """(rollout dict, run_info dict) of a saved run."""
    roll = torch.load(os.path.join(folder, "rollout.pt"), weights_only=False)
    with open(os.path.join(folder, "run_info.json")) as f:
        info = json.load(f)
    return roll, info
