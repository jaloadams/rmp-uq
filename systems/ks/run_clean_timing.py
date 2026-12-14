# owner: Janice Adams
"""
Clean timings for the paper's cost section (Kuramoto-Sivashinsky), one run at a time. Run from systems/ks on an idle machine
(systems/run_clean_timing.sh runs the Lorenz-63 script and this one after each other):

    python -u run_clean_timing.py

Short segments with the paper's settings (Colab model, M = 50, L = 1, short-window configuration; the cost per step does not
depend on the scaling, so the long window costs the same per step), extrapolated to the full horizons (500 and 2500 steps):
  alg3_fixed       Algorithm 3, fixed tau = 20, N_STEPS steps              -> s per particle-step
  alg3_trace       Algorithm 3, adaptive rule (trace form, tol 0.2, q 0.9) -> overhead factor over alg3_fixed
  mc               Monte Carlo with the full network (batched), 3000 samples, N_STEPS_MC steps -> s per sample-step
  nominal_linerr   nominal linearization-error curve, one tau, N_STEPS_NOM steps -> s per tau-step (cost is per tau)
  nominal_crosscov nominal cross-covariance curve, all candidate tau in one pass, N_STEPS_NOM steps -> s per step
  alg3_fixed_longconfig  40 steps of the long-window configuration (checks the per-step cost is the same)
  nominal_*_full_short   the short window's full nominal curves (13 tau, 500 steps), measured (TIMING_KS_FULL_NOMINAL=0 skips)
Nothing is saved except a row per case appended to systems/timing/clean_timing.csv.
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join("..", "..")))
import numpy as np
import pandas as pd
import torch

from uqcore.lightning_modules import RegressionModule
from uqcore.mlp import build_mlp
from uqcore.param_utils import build_param_layout
from uqcore import param_uncertainty as pun
from uqcore import uq_propagation as uqp
from uqcore import uq_lowrank as uqlr
from uqcore import uq_monte_carlo as uqmc
from uqcore import uq_linerr as uql
from uqcore import uq_coherence as uqc
from uqcore.timing import hardware_info
from sys_utils import models as md
from sys_utils import model_utils as mu
from sys_utils import colab_legacy as cl

COLAB_MODEL_DIR = "Data/Trained Models/ks_N200_mlp_w256_h4_dt0.02_colab_rk45_leakyrelu0.01_paper-0.59286361"
D, STATE_SHAPE = md.STATE_DIM, (md.STATE_DIM,)
THREADS = int(os.environ.get("TIMING_THREADS", 16))     # what the production runs used (run_overnight.py)
SCALING, STATE_STD, M, TAU, SEED = 5.0, 0.1, 50, 20, 0
N_STEPS = int(os.environ.get("TIMING_KS_STEPS", 80))    # Algorithm 3 segment (4 resamplings at tau = 20)
N_STEPS_LONG = 40                                       # long-window segment: checks that the cost per step does not depend on the configuration
FULL_SHORT_NOMINAL = os.environ.get("TIMING_KS_FULL_NOMINAL", "1") == "1"   # also run the full short-window nominal curves (~70 min)
N_STEPS_MC, N_MC = 20, 3000
N_STEPS_NOM = int(os.environ.get("TIMING_KS_NOM_STEPS", 50))
TAUS_SHORT = [1, 2, 5, 10, 15, 20, 30, 40, 50, 80, 120, 160, 250]     # candidate grids in the cross-cov caches
TAUS_LONG = [1, 2, 5, 10, 20, 40, 80, 120, 160, 250, 500, 1000]
FULL = {"short": 500, "long": 2500}
OUT = os.path.join("..", "timing", "clean_timing.csv")


def timed(fn):
    t0 = time.perf_counter()
    with uqlr.PeakMemory() as pm:
        out = fn()
    return out, time.perf_counter() - t0, pm.peak_gb


def main():
    torch.set_num_threads(THREADS)
    hw = hardware_info()
    print(hw, flush=True)
    base = dict(system="ks", threads=THREADS, machine=hw["machine"], cpu=hw["cpu"], torch=hw["torch"],
                timestamp=pd.Timestamp.now().isoformat(timespec="seconds"))
    model = build_mlp(D, negative_slope=0.01, **md.PAPER_MLP_CONFIG)
    lit, _ = mu.load_model(RegressionModule, model, COLAB_MODEL_DIR, dtype=torch.float64)
    theta_mean, theta_std = lit._param_stats
    layout = build_param_layout(lit)
    pun.recenter_model_at_recent_mean(lit, theta_mean, layout=layout)
    lit.eval()
    sigma = SCALING * theta_std.to(torch.float64)
    x0_np, _ = cl.colab_ic(prefer=("short",), verbose=False)
    x0 = torch.as_tensor(x0_np, dtype=torch.float64)
    g = torch.Generator().manual_seed(SEED)
    x0p = x0.unsqueeze(0) + STATE_STD * torch.randn(M, D, generator=g, dtype=torch.float64)
    rows = []

    common = dict(model=lit, x0_particles=x0p, sigma_theta=sigma, n_steps=N_STEPS, n_local_samples=1, out_dim=D,
                  state_shape=STATE_SHAPE, layout=layout, propagate_fn=uqp.propagate_full_gaussian,
                  propagation_mode=uqp.PROPAGATION_MODE_FULL_GAUSSIAN, seed=SEED, jacobian_backend="vmap",
                  keep_resume_state=False, verbose=False)
    g2 = torch.Generator().manual_seed(SEED)
    x0p_long = x0.unsqueeze(0) + 0.001 * torch.randn(M, D, generator=g2, dtype=torch.float64)
    long_kw = dict(common, x0_particles=x0p_long, sigma_theta=0.1 * theta_std.to(torch.float64), n_steps=N_STEPS_LONG)
    for case, kw_, extra in [("alg3_fixed", common, dict(resample_rule="fixed", resample_every=TAU)),
                             ("alg3_trace", common, dict(resample_rule="linerr", linerr_tol=0.2, linerr_quantile=0.9, linerr_chunk=1,
                                                         linerr_measure="trace", resample_every=0)),
                             ("alg3_fixed_longconfig", long_kw, dict(resample_rule="fixed", resample_every=TAU))]:
        N_seg = kw_["n_steps"]
        st, wall, peak = timed(lambda: uqp.linearized_rollout(**kw_, **extra))
        step_s = np.array([d["step_seconds"] for d in st["diag_hist"]])
        avg = (wall - step_s[0]) / max(len(step_s) - 1, 1)                  # after the first (warm-up) step
        row = dict(base, case=case, M=M, n_steps=N_seg, wall_s=wall, peak_gb=peak, avg_step_s=avg,
                   per_unit_step_s=avg / M, unit="particle-step")
        row.update({f"est_full_{k}_h": avg * n / 3600 for k, n in FULL.items()})
        rows.append(row); del st
        print(f"{case}: {avg:.2f} s per step, {avg / M:.3f} s per particle-step, peak {peak:.1f} GB", flush=True)

    _, wall, peak = timed(lambda: uqmc.monte_carlo_rollout_batched(model=lit, x0_mean=x0, state_std=STATE_STD * torch.ones(D, dtype=torch.float64),
                                                                   sigma_theta=sigma, n_particles=N_MC, n_steps=N_STEPS_MC,
                                                                   state_shape=STATE_SHAPE, seed=SEED, layout=layout))
    per = wall / (N_MC * N_STEPS_MC)
    row = dict(base, case=f"mc_N{N_MC}", M=N_MC, n_steps=N_STEPS_MC, wall_s=wall, peak_gb=peak, per_unit_step_s=per, unit="sample-step")
    row.update({f"est_full_{k}_h": per * N_MC * n / 3600 for k, n in FULL.items()})
    rows.append(row)
    print(f"mc N={N_MC}: {per * 1e6:.1f} us per sample-step", flush=True)
    # MC with N = S (the same sample count as Algorithm 3) over the full short window: identical conditions, whole run
    _, wall, peak = timed(lambda: uqmc.monte_carlo_rollout_batched(model=lit, x0_mean=x0, state_std=STATE_STD * torch.ones(D, dtype=torch.float64),
                                                                   sigma_theta=sigma, n_particles=M, n_steps=FULL["short"],
                                                                   state_shape=STATE_SHAPE, seed=SEED, layout=layout))
    per = wall / (M * FULL["short"])
    row = dict(base, case=f"mc_N{M}", M=M, n_steps=FULL["short"], wall_s=wall, peak_gb=peak, per_unit_step_s=per, unit="sample-step")
    row.update({f"est_full_{k}_h": per * M * n / 3600 for k, n in FULL.items()})
    rows.append(row)
    print(f"mc N={M}, {FULL['short']} steps: {wall:.1f} s, {per * 1e6:.1f} us per sample-step", flush=True)

    _, wall, peak = timed(lambda: uql.nominal_linerr_curves(lit, layout, sigma, x0, N_STEPS_NOM, [N_STEPS_NOM], STATE_SHAPE, D,
                                                            jacobian_backend="vmap", verbose=False))
    per = wall / N_STEPS_NOM
    row = dict(base, case="nominal_linerr", M=1, n_steps=N_STEPS_NOM, wall_s=wall, peak_gb=peak, per_unit_step_s=per, unit="tau-step")
    row.update(est_full_short_h=per * FULL["short"] * len(TAUS_SHORT) / 3600, est_full_long_h=per * FULL["long"] * len(TAUS_LONG) / 3600)
    rows.append(row)
    print(f"nominal linearization-error curve: {per:.2f} s per step per tau", flush=True)
    for key, taus in (("short", TAUS_SHORT), ("long", TAUS_LONG)):
        _, wall, peak = timed(lambda: uqc.crosscov_deficit_curves(lit, layout, sigma, x0, N_STEPS_NOM, taus, STATE_SHAPE, D,
                                                                  jacobian_backend="vmap", check=False, P0=STATE_STD ** 2))
        per = wall / N_STEPS_NOM
        row = dict(base, case=f"nominal_crosscov_{key}grid", M=len(taus), n_steps=N_STEPS_NOM, wall_s=wall, peak_gb=peak,
                   per_unit_step_s=per, unit="step (all tau)")
        row[f"est_full_{key}_h"] = per * FULL[key] / 3600
        rows.append(row)
        print(f"nominal cross-covariance curve, {len(taus)} tau: {per:.2f} s per step", flush=True)

    if FULL_SHORT_NOMINAL:      # measured, not extrapolated: the short window's full nominal curves (all candidate tau, 500 steps)
        _, wall, peak = timed(lambda: uql.nominal_linerr_curves(lit, layout, sigma, x0, FULL["short"], TAUS_SHORT, STATE_SHAPE, D,
                                                                jacobian_backend="vmap", verbose=False))
        rows.append(dict(base, case="nominal_linerr_full_short", M=len(TAUS_SHORT), n_steps=FULL["short"], wall_s=wall, peak_gb=peak,
                         unit="full curve", est_full_short_h=wall / 3600))
        print(f"full short-window linearization-error curve ({len(TAUS_SHORT)} tau): {wall / 60:.1f} min", flush=True)
        _, wall, peak = timed(lambda: uqc.crosscov_deficit_curves(lit, layout, sigma, x0, FULL["short"], TAUS_SHORT, STATE_SHAPE, D,
                                                                  jacobian_backend="vmap", check=False, P0=STATE_STD ** 2))
        rows.append(dict(base, case="nominal_crosscov_full_short", M=len(TAUS_SHORT), n_steps=FULL["short"], wall_s=wall, peak_gb=peak,
                         unit="full curve", est_full_short_h=wall / 3600))
        print(f"full short-window cross-covariance curve ({len(TAUS_SHORT)} tau): {wall / 60:.1f} min", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    full = pd.concat([pd.read_csv(OUT), df], ignore_index=True) if os.path.exists(OUT) else df   # columns differ by system
    full.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200):
        print(df[[c for c in ["case", "wall_s", "avg_step_s", "per_unit_step_s", "unit", "peak_gb", "est_full_short_h", "est_full_long_h"] if c in df]].to_string(index=False))
    print("appended to", OUT)


if __name__ == "__main__":
    main()
