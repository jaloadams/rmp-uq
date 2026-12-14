# owner: Janice Adams
"""
Clean timings for the paper's cost section (Lorenz-63), one run at a time. Run from systems/lorenz63 on an idle machine
(systems/run_clean_timing.sh runs this and the KS script one after the other):

    python -u run_clean_timing.py

Times, with the paper's settings (Colab model, scaling rc.ALPHA, main starting point, M = 100, L = 1, 600 steps):
  alg3_fixed     Algorithm 3, fixed tau = 20                          -> s per particle-step
  alg3_trace     Algorithm 3, adaptive rule (trace form, tol 0.2, q 0.9) -> overhead factor over alg3_fixed
  mc             Monte Carlo with the full network (batched), N_MC samples, 600 steps -> s per sample-step
  nominal_linerr nominal linearization-error curve, all candidate tau (TAUS)
  nominal_crosscov nominal cross-covariance curve, all candidate tau, started at P0
Algorithm 3 uses TIMING_JACOBIAN (default "loop": one particle at a time, as in Table 4; "mlp_batched": all particles at once).
Each case is repeated TIMING_REPEATS times (default 3). Nothing is saved except a row per case and repeat appended to systems/timing/clean_timing.csv. Evaluation-only diagnostics are off.
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join("..", "..")))
import numpy as np
import pandas as pd
import torch

from uqcore import uq_propagation as uqp
from uqcore import uq_monte_carlo as uqmc
from uqcore import uq_linerr as uql
from uqcore import uq_coherence as uqc
from uqcore import uq_lowrank as uqlr
from uqcore.timing import hardware_info
from sys_utils import revision_config as rc
from sys_utils import uq_runner as ur

THREADS = int(os.environ.get("TIMING_THREADS", 4))      # what the production runs used (run_colab_batch: 4 per run)
JACOBIAN = os.environ.get("TIMING_JACOBIAN", "loop")   # Algorithm 3 step: "loop" (one particle at a time; the paper's Table 4) or "mlp_batched" (all particles at once)
X0, M, TAU, N_STEPS, SEED = "colab", 100, 20, rc.N_STEPS, 0
N_MC = 10_000
N_MC_LIST = [M, N_MC]                                   # MC with N = S (same sample count as Algorithm 3) and a large N
REPEATS = int(os.environ.get("TIMING_REPEATS", 3))   # each case run this many times (run-to-run spread)
TAUS = [1, 2, 5, 10, 15, 20, 30, 40, 60, 80, 120]        # the candidate grid of the paper's nominal curves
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
    rows = []
    base = dict(system="lorenz63", threads=THREADS, machine=hw["machine"], cpu=hw["cpu"], torch=hw["torch"],
                timestamp=pd.Timestamp.now().isoformat(timespec="seconds"))

    for rp in range(REPEATS):
        for case, extra in [("alg3_fixed", dict(resample_every=TAU)),
                            ("alg3_trace", dict(resample_every=0, resample_rule="linerr", linerr_tol=rc.LINERR["tol"],
                                                linerr_quantile=rc.LINERR["quantile"], linerr_measure="trace"))]:
            s = rc.uq_settings(X0, M=M, seed=SEED, **extra)
            r, wall, peak = timed(lambda: ur.run_uq(s, num_threads=THREADS, jacobian_backend=JACOBIAN, n_steps=N_STEPS,
                                                    save=False, diagnostics=False))
            rows.append(dict(base, case=case, rep=rp, M=M, n_steps=N_STEPS, wall_s=wall, peak_gb=peak, jacobian_backend=JACOBIAN,
                             per_unit_step_s=wall / (M * N_STEPS), unit="particle-step"))
            print(f"{case} (rep {rp}): {wall:.1f} s, {wall / (M * N_STEPS) * 1e6:.0f} us per particle-step", flush=True)

    lit, theta_mean, theta_std, layout = rc.load_model()
    sigma = rc.sigma_theta(theta_std)
    x0 = rc.x0_mean(X0)
    std0 = rc.STATE_STD * torch.ones(rc.D, dtype=torch.float64)
    for rp in range(REPEATS):
        for n_mc in N_MC_LIST:
            _, wall, peak = timed(lambda: uqmc.monte_carlo_rollout_batched(model=lit, x0_mean=x0, state_std=std0, sigma_theta=sigma,
                                                                           n_particles=n_mc, n_steps=N_STEPS, state_shape=rc.STATE_SHAPE,
                                                                           seed=SEED, layout=layout))
            rows.append(dict(base, case=f"mc_N{n_mc}", rep=rp, M=n_mc, n_steps=N_STEPS, wall_s=wall, peak_gb=peak,
                             per_unit_step_s=wall / (n_mc * N_STEPS), unit="sample-step"))
            print(f"mc N={n_mc} (rep {rp}): {wall:.2f} s, {wall / (n_mc * N_STEPS) * 1e6:.2f} us per sample-step", flush=True)

        _, wall, peak = timed(lambda: uql.nominal_linerr_curves(lit, layout, sigma, x0, N_STEPS, TAUS, rc.STATE_SHAPE, rc.D,
                                                                jacobian_backend="loop", verbose=False))
        rows.append(dict(base, case="nominal_linerr", rep=rp, M=len(TAUS), n_steps=N_STEPS, wall_s=wall, peak_gb=peak, unit="all tau"))
        print(f"nominal linearization-error curve ({len(TAUS)} tau, rep {rp}): {wall:.1f} s", flush=True)
        _, wall, peak = timed(lambda: uqc.crosscov_deficit_curves(lit, layout, sigma, x0, N_STEPS, TAUS, rc.STATE_SHAPE, rc.D,
                                                                  jacobian_backend="loop", check=False, P0=rc.STATE_STD ** 2))
        rows.append(dict(base, case="nominal_crosscov", rep=rp, M=len(TAUS), n_steps=N_STEPS, wall_s=wall, peak_gb=peak, unit="all tau"))
        print(f"nominal cross-covariance curve ({len(TAUS)} tau, rep {rp}): {wall:.1f} s", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    full = pd.concat([pd.read_csv(OUT), df], ignore_index=True) if os.path.exists(OUT) else df   # columns differ by system
    full.to_csv(OUT, index=False)
    print(df[["case", "wall_s", "per_unit_step_s", "unit", "peak_gb"]].to_string(index=False))
    print("appended to", OUT)


if __name__ == "__main__":
    main()
