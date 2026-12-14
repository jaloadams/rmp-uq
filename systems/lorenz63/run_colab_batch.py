# owner: Janice Adams
"""
E1 batch (2026-11-30): every Lorenz-63 run of the numerics evidence plan, on the Colab model (rc.MODEL_COLAB,
scaling rc.ALPHA = 100). Run from systems/lorenz63 with the repo venv:

    python run_colab_batch.py --plan     # what would run, run counts, rough time; nothing is run
    python run_colab_batch.py --smoke    # ~2-5 min end-to-end check in Data/_smoke (MC -> UQ -> scoring);
                                         # nothing touches the real data folders
    caffeinate -i nohup python -u run_colab_batch.py > Data/colab_batch_stdout.log 2>&1 &     # the full batch

Stages (in order; pick a subset with --stages mc uq score):
    mc     MC references (rc.mc_settings / rc.mc_nested_settings): reference + independent replicate at
           A, B, colab; scaling sweep, theta-only / x0-only and nested runs at A
    uq     Algorithm 1 / 3 runs, in parallel worker processes (groups below)
    score  reference caches, per-run metrics (uq_scoring.score_run), baselines.csv (MC with N samples,
           Gaussian oracle) and summary.csv, in uq_scoring.METRICS_DIR (one folder per model)

UQ groups (existing runs are skipped, so the script can be restarted after an interruption):
    main      A, B, colab: Algorithm 1 + Algorithm 3 (M = 1000 and 100, tau = 20), 5 seeds      (F1, F2)
    grid      A: tau in rc.TAUS x M in rc.MS, 5 seeds                                             (F3, T1, F10)
    ic        B, colab: tau in {5, 10, 40, 80} at M = 100, 5 seeds (tau = 20 is in main)        (IC appendix, T1)
    ablation  A, M in {100, 1000}, 3 seeds: (c) cross-cov reset only, (e) zero both, 3D neglected (T2)
    scaling   A: Algorithm 1 + Algorithm 3 (M = 1000, tau = 20) at 0.1x, 0.3x, 3x, 10x the main scaling (F8)
    trigger   M = 100, 3 seeds: tol 0.2 with both error measures (coord, trace) at A, B, colab;
              tol 0.05 and 0.1 (coord) at A; fixed tau = 20 with eps tracked at A, B, colab         (T1, F5, decision 4)
    tracked   A, M = 100, 3 seeds: fixed tau in {5, 10, 15, 30, 40, 80} with eps tracked         (F4 tracked markers)
    tracesweep colab, 3 seeds: trace-form trigger at tol 0.2 for M in {10, 30, 300, 1000}, and at M = 100 for
              tol in {0.02, 0.05, 0.1, 0.3, 0.4} (the trace-form counterpart of mgrid / tolsweep: 2a, 4a, 4b)
    taugap    A, B, colab, M = 100, 5 seeds: fixed tau in {60, 120}, plus 15, 30 at A and B (measured curve on the nominal grid, F4 3b)
    scalemain colab (the paper's main configuration), at 0.1x, 0.3x, 3x, 10x the main scaling (rc.ALPHAS_UQ):
              Algorithm 1; Algorithm 3 at M = 100, fixed tau in {5, 10, 20, 40, 80} (5 seeds) and the trace-form
              trigger at tol 0.2 (3 seeds). MC reference + replicate (S_alpha each) at each scaling; the score stage
              writes baselines_scaling.csv (MC with N samples, noise floor, Gaussian oracle) (R1.3, R3.2)

Not in this batch (quick notebook steps once the runs exist): the nominal tau curves (linerr_nominal_vs_tau,
crosscov_L_vs_tau), the piecewise schedules (coherence notebook section 4) and the one-step remainder check.

Progress: Data/colab_batch.log (also printed).
"""
import argparse
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join("..", "..")))  # repo root, so uqcore is importable

import numpy as np
import pandas as pd
import torch

from uqcore import uq_monte_carlo as uqmc
from uqcore.timing import hardware_info
from sys_utils import revision_config as rc
from sys_utils import uq_runner as ur
from sys_utils import uq_scoring as sc

# ---------------------------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------------------------
N_PARALLEL = 6               # UQ runs at a time (as in MLP_Lorenz63_run_uq_sweeps.ipynb)
THREADS_PER_RUN = 4
JACOBIAN_BACKEND = "loop"    # fastest for d = 3
MC_THREADS = 16
SCORE_PARALLEL = 8
SCORE_THREADS = 2
MC_NS = [10, 30, 100, 300, 1000, 3000, 10000, 100000]   # MC baseline sizes (first N of the replicate)

IC_X0 = ["B", "colab"]
IC_TAUS = [5, 10, 40, 80]
IC_M = 100
TRIGGER_X0 = ["A", "B", "colab"]
TRIGGER_M = 100
TRIGGER_SEEDS = [0, 1, 2]
TRIGGER_MAIN_TOL = 0.2
TRIGGER_EXTRA_TOLS = [0.05, 0.1]         # coord only, at A: the "resets too often" caveat
TRACKED_TAUS = [5, 10, 15, 30, 40, 80]   # tau = 20 tracked runs are in the trigger group
TRACKED_M = 100
FIGS_X0 = "colab"            # figs group: trigger runs needed only by the paper figures (joint plots)
FIGS_TRIGGER_M = [1000]
TOLSWEEP_X0 = "colab"        # tolsweep group: fills in the fixed-tau curve and the trigger tolerances at colab
TOLSWEEP_M = 100
TOLSWEEP_TAUS = [1, 2, 15, 30]          # 5, 10, 20, 40, 80 exist (ic / main groups), 5 seeds
TOLSWEEP_TOLS = [0.05, 0.1, 0.3, 0.4]   # 0.2 exists (trigger group), 3 seeds
TRACESWEEP_X0 = "colab"      # tracesweep group: trace-form trigger across M (tol 0.2) and across tolerances (M = 100)
TRACESWEEP_MS = [10, 30, 300, 1000]      # M = 100 exists (trigger group)
TRACESWEEP_TOLS = [0.02, 0.05, 0.1, 0.3, 0.4]   # 0.2 exists (trigger group)
TAUGAP_X0 = ["A", "B", "colab"]   # taugap group: measured fixed-tau curve at tau = 60, 120 (nominal grid goes to 120)
TAUGAP_TAUS = [60, 120]
TAUGAP_EXTRA = {"A": [15, 30], "B": [15, 30]}   # gaps between the measured and nominal grids (colab has 15, 30)
TAUGAP_M = 100
SCALEMAIN_X0 = "colab"      # scalemain group: scaling sweep at the paper's main configuration
SCALEMAIN_M = 100
SCALEMAIN_TAUS = [5, 10, 20, 40, 80]
SCALEMAIN_NS = [10, 30, 100, 300, 1000, 3000, 10000, 20000]   # MC baselines; N = S_alpha (whole replicate) = noise floor
MGRID_X0 = "colab"           # mgrid group: the full tau x M grid (as at A) at colab; existing runs are skipped
MGRID_TAUS = [1, 2, 5, 10, 20, 40, 80]
SCHED_X0 = "colab"            # sched group: piecewise schedules (tau1 until SCHED_SWITCH, then tau2), F6
SCHED_M = 100
SCHED_PAIRS = [(20, 1), (20, 5), (1, 20), (5, 20)]
SCHED_SWITCHES = [80, 200]    # steps: t = 0.8 (colab MC spread at 90% of its plateau) and t = 2 (spreading / lobe splitting over)


def piecewise_steps(tau1, tau2, switch, n=rc.N_STEPS):
    """Stored indices of the resets: every tau1 steps up to `switch`, then every tau2 steps."""
    first = list(range(tau1, switch + 1, tau1))
    last = first[-1] if first else 0
    return list(first + list(range(last + tau2, n + 1, tau2)))

US_PER_PARTICLE_STEP = 470   # measured on the Studio for the old model, 4 threads, loop backend (same architecture)
TRACK_COST = 1.5             # eps tracking / trigger cost relative to plain Algorithm 3

LOG = os.path.join("Data", "colab_batch.log")


def log(msg, path=None):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(path or LOG, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------------------------
# plans
# ---------------------------------------------------------------------------------------------
def mc_plan():
    plan = []
    for x in rc.X0_MAIN:
        plan.append(("reference", rc.mc_settings(x, seed=rc.MC["seed_ref"])))
        plan.append(("replicate", rc.mc_settings(x, seed=rc.MC["seed_rep"])))
    for src in ("theta", "x0"):
        plan.append((f"{src} only", rc.mc_settings(rc.X0_ABLATION, source=src, S=rc.MC["S_decomp"])))
    for a in rc.MC["alphas"]:
        plan.append((f"scaling {a:g}", rc.mc_settings(rc.X0_ABLATION, alpha=a, S=rc.MC["S_alpha"])))
    plan.append(("nested", rc.mc_nested_settings(rc.X0_ABLATION)))
    for a in rc.ALPHAS_UQ:                                                  # scalemain: reference + replicate
        plan.append((f"scalemain ref {a:g}", rc.mc_settings(SCALEMAIN_X0, alpha=a, S=rc.MC["S_alpha"],
                                                             seed=rc.MC["seed_ref"])))
        plan.append((f"scalemain rep {a:g}", rc.mc_settings(SCALEMAIN_X0, alpha=a, S=rc.MC["S_alpha"],
                                                             seed=rc.MC["seed_rep"])))
    return plan


def uq_plan():
    plan = []
    for x in rc.X0_MAIN:                                                    # main
        plan.append(("main", rc.uq_settings(x, method="alg1")))
        for M in rc.MS_MAIN:
            for sd in rc.UQ_SEEDS_MAIN:
                plan.append(("main", rc.uq_settings(x, M=M, seed=sd)))
    for tau in rc.TAUS:                                                     # grid
        for M in rc.MS:
            for sd in rc.UQ_SEEDS:
                plan.append(("grid", rc.uq_settings(rc.X0_ABLATION, M=M, resample_every=tau, seed=sd)))
    for x in IC_X0:                                                         # ic
        for tau in IC_TAUS:
            for sd in rc.UQ_SEEDS:
                plan.append(("ic", rc.uq_settings(x, M=IC_M, resample_every=tau, seed=sd)))
    for M in rc.MS_ABLATION:                                                # ablation
        for sd in rc.UQ_SEEDS_ALPHA:
            for tau in rc.TAUS_ABLATION:
                plan.append(("ablation", rc.uq_settings(rc.X0_ABLATION, M=M, resample_every=0,
                                                        crosscov_reset_every=tau, seed=sd)))
                plan.append(("ablation", rc.uq_settings(rc.X0_ABLATION, M=M, resample_every=0,
                                                        cov_reset_every=tau, seed=sd)))
            plan.append(("ablation", rc.uq_settings(rc.X0_ABLATION, M=M, resample_every=20,
                                                    neglect_crosscov=True, seed=sd)))
    for a in rc.ALPHAS_UQ:                                                  # scaling
        plan.append(("scaling", rc.uq_settings(rc.X0_ABLATION, method="alg1", alpha=a)))
        for sd in rc.UQ_SEEDS_ALPHA:
            plan.append(("scaling", rc.uq_settings(rc.X0_ABLATION, alpha=a, seed=sd)))
    q = rc.LINERR["quantile"]
    for x in TRIGGER_X0:                                                    # trigger
        for sd in TRIGGER_SEEDS:
            for meas in ("coord", "trace"):
                plan.append(("trigger", rc.uq_settings(x, M=TRIGGER_M, seed=sd, resample_rule="linerr",
                                                       linerr_tol=TRIGGER_MAIN_TOL, linerr_quantile=q,
                                                       linerr_measure=meas)))
            plan.append(("trigger", rc.uq_settings(x, M=TRIGGER_M, resample_every=20, seed=sd,
                                                   track_linerr=True, linerr_quantile=q)))
            if x == rc.X0_ABLATION:
                for tol in TRIGGER_EXTRA_TOLS:
                    plan.append(("trigger", rc.uq_settings(x, M=TRIGGER_M, seed=sd, resample_rule="linerr",
                                                           linerr_tol=tol, linerr_quantile=q)))
    for tau in TOLSWEEP_TAUS:                                               # tolsweep (accuracy vs interval, colab)
        for sd in rc.UQ_SEEDS:
            plan.append(("tolsweep", rc.uq_settings(TOLSWEEP_X0, M=TOLSWEEP_M, resample_every=tau, seed=sd)))
    for tol in TOLSWEEP_TOLS:
        for sd in TRIGGER_SEEDS:
            plan.append(("tolsweep", rc.uq_settings(TOLSWEEP_X0, M=TOLSWEEP_M, seed=sd, resample_rule="linerr",
                                                     linerr_tol=tol, linerr_quantile=q, linerr_measure="coord")))
    for M in TRACESWEEP_MS:                                                 # tracesweep (trace-form trigger, colab)
        for sd in TRIGGER_SEEDS:
            plan.append(("tracesweep", rc.uq_settings(TRACESWEEP_X0, M=M, seed=sd, resample_rule="linerr", linerr_tol=TRIGGER_MAIN_TOL,
                                                       linerr_quantile=q, linerr_measure="trace")))
    for tol in TRACESWEEP_TOLS:
        for sd in TRIGGER_SEEDS:
            plan.append(("tracesweep", rc.uq_settings(TRACESWEEP_X0, M=TOLSWEEP_M, seed=sd, resample_rule="linerr", linerr_tol=tol,
                                                       linerr_quantile=q, linerr_measure="trace")))
    for x in TAUGAP_X0:                                                     # taugap (tau = 60, 120 at M = 100)
        for tau in TAUGAP_TAUS + TAUGAP_EXTRA.get(x, []):
            for sd in rc.UQ_SEEDS:
                plan.append(("taugap", rc.uq_settings(x, M=TAUGAP_M, resample_every=tau, seed=sd)))
    for tau in MGRID_TAUS:                                                  # mgrid (tau x M grid at colab)
        for M in rc.MS:
            for sd in rc.UQ_SEEDS:
                plan.append(("mgrid", rc.uq_settings(MGRID_X0, M=M, resample_every=tau, seed=sd)))
    for M in rc.MS:                                                         # mgrid: the trigger at every M (3 seeds)
        for sd in TRIGGER_SEEDS:
            plan.append(("mgrid", rc.uq_settings(MGRID_X0, M=M, seed=sd, resample_rule="linerr", linerr_tol=TRIGGER_MAIN_TOL,
                                                  linerr_quantile=q, linerr_measure="coord")))
    for sw in SCHED_SWITCHES:                                               # sched (piecewise schedules, F6)
        for t1, t2 in SCHED_PAIRS:
            for sd in TRIGGER_SEEDS:
                s = rc.uq_settings(SCHED_X0, M=SCHED_M, resample_every=0, seed=sd)
                plan.append(("sched", dict(s, resample_rule="steps", resample_steps=piecewise_steps(t1, t2, sw),
                                           schedule=f"{t1}to{t2}at{sw}")))
    for M in FIGS_TRIGGER_M:                                                # figs (paper figure extras)
        plan.append(("figs", rc.uq_settings(FIGS_X0, M=M, seed=0, resample_rule="linerr",
                                             linerr_tol=TRIGGER_MAIN_TOL, linerr_quantile=q, linerr_measure="coord")))
    for tau in TRACKED_TAUS:                                                # tracked
        for sd in TRIGGER_SEEDS:
            plan.append(("tracked", rc.uq_settings(rc.X0_ABLATION, M=TRACKED_M, resample_every=tau, seed=sd,
                                                   track_linerr=True, linerr_quantile=q)))
    for a in rc.ALPHAS_UQ:                                                  # scalemain (main configuration)
        plan.append(("scalemain", rc.uq_settings(SCALEMAIN_X0, method="alg1", alpha=a)))
        for tau in SCALEMAIN_TAUS:
            for sd in rc.UQ_SEEDS:
                plan.append(("scalemain", rc.uq_settings(SCALEMAIN_X0, M=SCALEMAIN_M, resample_every=tau, seed=sd,
                                                          alpha=a)))
        for sd in TRIGGER_SEEDS:
            plan.append(("scalemain", rc.uq_settings(SCALEMAIN_X0, M=SCALEMAIN_M, seed=sd, resample_rule="linerr",
                                                      linerr_tol=TRIGGER_MAIN_TOL, linerr_quantile=q,
                                                      linerr_measure="trace", alpha=a)))
    seen, out = set(), []                                                   # main and grid share runs at A
    for g, s in plan:
        f = rc.uq_dir(s)
        if f not in seen:
            seen.add(f)
            out.append((g, s))
    return out


def uq_cost_s(s):
    c = 1.0 if s["method"] == "alg1" else s["M"]
    if s.get("resample_rule") == "linerr" or s.get("track_linerr"):
        c *= TRACK_COST
    return c * s["n_steps"] * US_PER_PARTICLE_STEP * 1e-6


def show_plan():
    print(f"model {rc.MODEL_DIR}\n  theta = {rc.THETA}, ALPHA = {rc.ALPHA:g}, state std {rc.STATE_STD:g}, "
          f"{rc.N_STEPS} steps, RMP defaults {rc.RMP}, LINERR {rc.LINERR}")
    print(f"  UQ runs -> {rc.UQ_DIR}, MC -> {rc.MC_DIR}, scores -> {sc.METRICS_DIR}\n")
    mp_ = mc_plan()
    rows = [dict(what=g, x0=s["x0_name"], source=s["source"], alpha=s["alpha"], S=s["S"], seed=s["seed"],
                 exists=rc.run_exists(rc.mc_dir(s)), GB=(s["n_steps"] + 1) * s["S"] * rc.D * 8 / 1e9) for g, s in mp_]
    mdf = pd.DataFrame(rows)
    with pd.option_context("display.width", 200):
        print(mdf.to_string(index=False))
    todo = mdf[~mdf.exists]
    print(f"\nMC: {len(todo)} of {len(mdf)} to generate, {todo.GB.sum():.1f} GB, "
          f"~{(todo.S * rc.N_STEPS).sum() * 4.5e-6 / 60:.0f} min at ~4.5 us per sample-step\n")
    up = uq_plan()
    udf = pd.DataFrame([dict(group=g, x0=s["x0_name"], variant=rc.uq_variant(s), M=s["M"],
                             tau=s["resample_every"] or "never", alpha=s["alpha"], seed=s["seed"],
                             exists=rc.run_exists(rc.uq_dir(s)), cost_s=uq_cost_s(s)) for g, s in up])
    todo = udf[~udf.exists]
    summ = udf.groupby("group").agg(runs=("exists", "size"), done=("exists", "sum"),
                                    compute_h=("cost_s", lambda c: c.sum() / 3600))
    print(summ.round(2).to_string())
    total_h = todo.cost_s.sum() / 3600
    print(f"\nUQ: {len(todo)} of {len(udf)} to run; ~{total_h:.1f} h of compute at {THREADS_PER_RUN} threads, "
          f"so roughly {total_h / N_PARALLEL:.1f} h wall with {N_PARALLEL} in parallel (old-model timing; "
          f"--smoke prints the measured cost on this model)")
    return mdf, udf


# ---------------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------------
def generate_mc(settings, model):
    """One MC run (same as MLP_Lorenz63_generate_mc_data.ipynb's generate())."""
    lit, theta_mean, theta_std, layout = model
    s = settings
    folder = rc.mc_dir(s)
    x0m = torch.tensor(s["x0"], dtype=torch.float64)
    std0 = (s["state_std"] if s["source"] in ("both", "x0", "nested") else 0.0) * torch.ones(rc.D, dtype=torch.float64)
    sig = (rc.sigma_theta(theta_std, s["alpha"]) if s["source"] in ("both", "theta", "nested")
           else torch.zeros_like(theta_std))
    group = s["nested_J"] if s["source"] == "nested" else 1
    t0 = time.perf_counter()
    samples = uqmc.monte_carlo_rollout_batched(lit, x0m, std0, sig, s["S"], s["n_steps"], rc.STATE_SHAPE,
                                               seed=s["seed"], layout=layout, theta_mean=theta_mean,
                                               chunk_size=rc.MC["chunk_size"], theta_group_size=group)
    wall = time.perf_counter() - t0
    finite = torch.isfinite(samples).all(dim=(0, 2))
    os.makedirs(folder, exist_ok=True)
    uqmc.save_mc_rollout(folder, samples, meta=s, overwrite=True)
    k_tp = int(round(rc.T_PRED / rc.DT))
    info = dict(settings=s, timestamp=datetime.now().isoformat(timespec="seconds"),
                wall_time_s=wall, particle_steps_per_s=s["S"] * s["n_steps"] / wall,
                n_nonfinite=int((~finite).sum()),
                std_at_Tp=samples[k_tp][finite].std(dim=0).tolist() if k_tp <= s["n_steps"] else None,
                peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6),
                theta_std_mean=float(theta_std.mean()), sigma_theta_mean=float(sig.mean()),
                chunk_size=rc.MC["chunk_size"], **hardware_info())
    with open(os.path.join(folder, "run_info.json"), "w") as f:     # written last: marks the run complete
        json.dump(info, f, indent=2)
    return info


def stage_mc(plan):
    torch.set_num_threads(MC_THREADS)
    model = rc.load_model()
    todo = [(g, s) for g, s in plan if not rc.run_exists(rc.mc_dir(s))]
    log(f"MC: {len(todo)} of {len(plan)} to generate (theta_std mean {model[2].mean():.3e}, ALPHA {rc.ALPHA:g})")
    for i, (g, s) in enumerate(todo, 1):
        try:
            info = generate_mc(s, model)
            log(f"MC {i}/{len(todo)} {g:12s} {s['x0_name']:5s} S={s['S']:>7,} alpha={s['alpha']:g}: "
                f"{info['wall_time_s']:.0f} s, non-finite {info['n_nonfinite']}")
        except Exception:
            log(f"MC {i}/{len(todo)} FAILED {g} {s['x0_name']}\n{traceback.format_exc()}")


def stage_uq(plan, n_parallel=N_PARALLEL):
    todo = [(g, s) for g, s in plan if not rc.run_exists(rc.uq_dir(s))]
    todo.sort(key=lambda gs: -uq_cost_s(gs[1]))           # longest first
    log(f"UQ: {len(todo)} of {len(plan)} to run, {n_parallel} in parallel x {THREADS_PER_RUN} threads")
    if not todo:
        return
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_parallel, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(ur.run_uq, s, num_threads=THREADS_PER_RUN, jacobian_backend=JACOBIAN_BACKEND): (g, s)
                for g, s in todo}
        n_fail = 0
        for i, fut in enumerate(as_completed(futs), 1):
            g, s = futs[fut]
            tag = (f"{g:8s} {s['x0_name']:5s} {rc.uq_variant(s):18s} M={s['M']:<5} "
                   f"tau={s['resample_every'] or 'never':<5} a={s['alpha']:g} seed={s['seed']}")
            try:
                r = fut.result()
                log(f"UQ [{(time.perf_counter() - t0) / 60:6.1f} min] {i}/{len(todo)} {r['status']} {tag} "
                    f"({r.get('wall_time_s', float('nan')) / 60:.1f} min)")
            except Exception as e:
                n_fail += 1
                log(f"UQ [{(time.perf_counter() - t0) / 60:6.1f} min] {i}/{len(todo)} FAILED {tag}: {e!r}")
    log(f"UQ done in {(time.perf_counter() - t0) / 3600:.2f} h, {n_fail} failed")


def stage_score(n_parallel=SCORE_PARALLEL, baselines=True):
    os.makedirs(sc.METRICS_DIR, exist_ok=True)
    runs = rc.find_uq_runs()                                  # this model's runs only
    log(f"score: {len(runs)} UQ runs of {rc.model_tag()} on disk; metrics in {sc.METRICS_DIR}")
    torch.set_num_threads(MC_THREADS)
    refs = {}
    for f in runs["folder"]:
        s = json.load(open(os.path.join(f, "run_info.json")))["settings"]
        refs.setdefault(rc.mc_dir(sc.reference_settings(s)), None)
    for ref in refs:
        if rc.run_exists(ref):
            sc.reference_cache(ref)
        else:
            log(f"score: MISSING reference {os.path.basename(ref)}")
    log(f"score: {len(refs)} reference caches ready")
    torch.set_num_threads(SCORE_THREADS)
    folders = list(runs["folder"])
    t0, counts = time.perf_counter(), {}
    with ProcessPoolExecutor(max_workers=n_parallel, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(sc.score_run, f): f for f in folders}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except Exception as e:
                r = dict(status="failed", folder=futs[fut], error=repr(e))
            counts[r["status"]] = counts.get(r["status"], 0) + 1
            if r["status"] not in ("scored", "exists"):
                log(f"score: {r['status']} {os.path.basename(r['folder'])} {r.get('error', r.get('reference', ''))}")
            elif i % 50 == 0:
                log(f"score: {i}/{len(folders)} ({(time.perf_counter() - t0) / 60:.1f} min)")
    log(f"score: {counts} in {(time.perf_counter() - t0) / 60:.1f} min")
    if baselines:
        write_baselines()
        write_scale_baselines()
    write_summary(folders)


def write_baselines(x0s=None, ns=MC_NS, n_steps=None):
    """MC with N samples (first N of the replicate) and the Gaussian oracle, as in the metrics notebook."""
    path = os.path.join(sc.METRICS_DIR, "baselines.csv")
    if os.path.exists(path):
        log(f"score: {path} exists, kept")
        return
    torch.set_num_threads(MC_THREADS)
    parts = []
    for x in (x0s or rc.X0_MAIN):
        steps = n_steps or rc.N_STEPS
        ref_dir = rc.mc_dir(rc.mc_settings(x, seed=rc.MC["seed_ref"], n_steps=steps))
        rep_dir = rc.mc_dir(rc.mc_settings(x, seed=rc.MC["seed_rep"], n_steps=steps))
        if not (rc.run_exists(ref_dir) and rc.run_exists(rep_dir)):
            log(f"score: no reference/replicate for {x}, baselines skipped")
            continue
        ref = sc.reference_cache(ref_dir)
        rep, _ = uqmc.load_mc_rollout(rep_dir)
        rep = rep.numpy()
        for N in [n for n in ns if n <= rep.shape[1]]:
            df = sc.score_samples(rep[:, :N], ref, f"MC N={N}")
            df["x0_name"], df["N"] = x, N
            parts.append(df)
        df = sc.score_oracle(ref)
        df["x0_name"], df["N"] = x, np.nan
        parts.append(df)
        log(f"score: baselines for {x} done")
        del rep
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(path, index=False)


def write_scale_baselines(x0=SCALEMAIN_X0, ns=SCALEMAIN_NS):
    """baselines_scaling.csv: at each scaling in rc.ALPHAS_UQ, MC with N samples (first N of the replicate; N = the
    whole replicate is the noise floor) and the Gaussian oracle, scored against that scaling's reference."""
    path = os.path.join(sc.METRICS_DIR, "baselines_scaling.csv")
    if os.path.exists(path):
        log(f"score: {path} exists, kept")
        return
    torch.set_num_threads(MC_THREADS)
    parts = []
    for a in rc.ALPHAS_UQ:
        ref_dir = rc.mc_dir(rc.mc_settings(x0, alpha=a, S=rc.MC["S_alpha"], seed=rc.MC["seed_ref"]))
        rep_dir = rc.mc_dir(rc.mc_settings(x0, alpha=a, S=rc.MC["S_alpha"], seed=rc.MC["seed_rep"]))
        if not (rc.run_exists(ref_dir) and rc.run_exists(rep_dir)):
            log(f"score: no reference/replicate for {x0} at alpha {a:g}, scaling baselines skipped")
            continue
        ref = sc.reference_cache(ref_dir)
        rep, _ = uqmc.load_mc_rollout(rep_dir)
        rep = rep.numpy()
        for N in [n for n in ns if n <= rep.shape[1]]:
            df = sc.score_samples(rep[:, :N], ref, f"MC N={N}")
            df["x0_name"], df["alpha"], df["N"] = x0, a, N
            parts.append(df)
        df = sc.score_oracle(ref)
        df["x0_name"], df["alpha"], df["N"] = x0, a, np.nan
        parts.append(df)
        log(f"score: scaling baselines for {x0} at alpha {a:g} done")
        del rep
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(path, index=False)


def write_summary(folders):
    """summary.csv: one row per scored run (same columns as the metrics notebook, plus the error measure)."""
    rows = []
    for f in folders:
        p = os.path.join(f, "metrics_info.json")
        if not os.path.exists(p):
            continue
        info = json.load(open(os.path.join(f, "run_info.json")))
        mi = json.load(open(p))
        s = info["settings"]
        rows.append(dict(folder=f, x0=s["x0_name"], alpha=s["alpha"], method=s["method"], variant=rc.uq_variant(s),
                         M=s["M"], tau=s["resample_every"] if s["resample_every"] else np.inf, seed=s["seed"],
                         resample_rule=s.get("resample_rule", "fixed"), linerr_tol=s.get("linerr_tol", np.nan),
                         linerr_quantile=s.get("linerr_quantile", np.nan),
                         linerr_measure=s.get("linerr_measure", "coord"),
                         track_linerr=bool(s.get("track_linerr", False)),
                         n_resamplings=info.get("n_resamplings", np.nan), wall_s=info["wall_time_s"],
                         **mi["windows"]))
    pd.DataFrame(rows).to_csv(os.path.join(sc.METRICS_DIR, "summary.csv"), index=False)
    log(f"score: summary.csv with {len(rows)} runs")


# ---------------------------------------------------------------------------------------------
# smoke test: the whole pipeline at toy size in Data/_smoke (real data folders untouched)
# ---------------------------------------------------------------------------------------------
def smoke():
    root = os.path.join("Data", "_smoke")
    real_uq_dir = rc.UQ_DIR
    rc.MC_DIR, rc.UQ_DIR = os.path.join(root, "mc"), os.path.join(root, "uq")
    sc.METRICS_DIR = os.path.join(root, "metrics")
    slog = os.path.join(root, "smoke.log")
    os.makedirs(root, exist_ok=True)
    say = lambda m: log(m, slog)
    n_steps, S = 60, 2000
    rc.MC["S_ref"] = S                       # in this process only: references for the smoke runs
    torch.set_num_threads(THREADS_PER_RUN)

    lit, theta_mean, theta_std, layout = rc.load_model()
    sig = rc.sigma_theta(theta_std)
    say(f"model {rc.MODEL_DIR} (theta = {rc.THETA}): {layout.num_real_params:,} params, theta_std mean "
        f"{theta_std.mean():.4e} (expect 1.285e-06), ALPHA {rc.ALPHA:g} -> sigma_theta mean {sig.mean():.4e} "
        f"(expect 1.285e-04)")
    say(f"scaling sweep: MC {rc.MC['alphas']}, UQ {rc.ALPHAS_UQ}; LINERR {rc.LINERR}")
    say(f"example folders: {os.path.basename(rc.uq_dir(rc.uq_settings('A')))} | "
        f"{os.path.basename(rc.mc_dir(rc.mc_settings('A')))}")

    mc_cases = [rc.mc_settings(x, S=S, n_steps=n_steps) for x in rc.X0_MAIN]
    mc_cases.append(rc.mc_settings("A", S=S, n_steps=n_steps, seed=rc.MC["seed_rep"]))    # replicate (baselines)
    for s in mc_cases:
        info = generate_mc(s, (lit, theta_mean, theta_std, layout))
        say(f"MC {s['x0_name']} seed {s['seed']}: S = {S}, {n_steps} steps, {info['wall_time_s']:.1f} s, "
            f"non-finite {info['n_nonfinite']}")

    cases = [("alg1", rc.uq_settings("A", method="alg1", n_steps=n_steps)),
             ("alg3 tau 20", rc.uq_settings("A", M=20, n_steps=n_steps)),
             ("xcreset 20", rc.uq_settings("A", M=20, resample_every=0, crosscov_reset_every=20, n_steps=n_steps)),
             ("neglect", rc.uq_settings("A", M=20, resample_every=20, neglect_crosscov=True, n_steps=n_steps)),
             ("trigger coord", rc.uq_settings("B", M=20, resample_rule="linerr", linerr_tol=0.2, n_steps=n_steps)),
             ("trigger trace", rc.uq_settings("colab", M=20, resample_rule="linerr", linerr_tol=0.2,
                                              linerr_measure="trace", n_steps=n_steps)),
             ("tracked tau 20", rc.uq_settings("A", M=20, resample_every=20, track_linerr=True, n_steps=n_steps))]
    per_ps = {}
    for name, s in cases:
        r = ur.run_uq(s, num_threads=THREADS_PER_RUN, jacobian_backend=JACOBIAN_BACKEND, overwrite=True)
        info = json.load(open(os.path.join(r["folder"], "run_info.json")))
        us = r["wall_time_s"] / (s["M"] * n_steps) * 1e6
        per_ps[name] = us
        say(f"UQ {name:15s}: {r['wall_time_s']:.1f} s ({us:.0f} us per particle-step), "
            f"{info['n_resamplings']} resamplings")
    for name, s in cases:
        r = sc.score_run(rc.uq_dir(s), overwrite=True)
        mi = json.load(open(os.path.join(rc.uq_dir(s), "metrics_info.json")))
        w = mi["windows"]
        say(f"score {name:15s}: {r['status']}; growth window: mean_err {w.get('mean_err | growth (t<=2)', np.nan):.3g}, "
            f"std_err {w.get('std_err | growth (t<=2)', np.nan):.3g}, w2 {w.get('w2 | growth (t<=2)', np.nan):.3g}, "
            f"ce {w.get('ce | growth (t<=2)', np.nan):.3g}")
    write_baselines(x0s=["A"], ns=[10, 100, S], n_steps=n_steps)
    write_summary([rc.uq_dir(s) for _, s in cases])

    us = per_ps["alg3 tau 20"]
    rc.UQ_DIR = real_uq_dir                        # the real batch: which runs still have to be done
    todo = [s for _, s in uq_plan() if not rc.run_exists(rc.uq_dir(s))]
    comp_h = sum(uq_cost_s(s) for s in todo) / 3600 * us / US_PER_PARTICLE_STEP
    say(f"measured {us:.0f} us per particle-step at M = 20 (overhead-heavy; M = 1000 is cheaper per particle). "
        f"Full UQ batch: <= ~{comp_h:.1f} h compute, ~{comp_h / N_PARALLEL:.1f} h wall with {N_PARALLEL} in parallel")
    say(f"smoke test OK. Output in {root} (safe to delete).")


# ---------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="show the planned runs and exit")
    ap.add_argument("--smoke", action="store_true", help="toy-size end-to-end check in Data/_smoke")
    ap.add_argument("--stages", nargs="+", default=["mc", "uq", "score"], choices=["mc", "uq", "score"])
    ap.add_argument("--groups", nargs="+", default=None,
                    help="UQ groups to run (main grid ic ablation scaling trigger tracked figs tolsweep mgrid sched taugap tracesweep scalemain); default all")
    args = ap.parse_args()
    if args.plan:
        show_plan()
    elif args.smoke:
        smoke()
    else:
        t_all = time.perf_counter()
        log(f"=== start: model {rc.MODEL_DIR}, ALPHA {rc.ALPHA:g}, stages {args.stages}, groups {args.groups or 'all'}")
        if "mc" in args.stages:
            stage_mc(mc_plan())
        if "uq" in args.stages:
            up = uq_plan()
            if args.groups:
                up = [(g, s) for g, s in up if g in args.groups]
            stage_uq(up)
        if "score" in args.stages:
            stage_score()
        log(f"=== all done in {(time.perf_counter() - t_all) / 3600:.2f} h")
