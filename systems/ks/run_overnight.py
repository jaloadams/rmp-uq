# owner: Janice Adams
"""
Overnight KS Algorithm 3 runs (same configuration and output format as MLP_KS_fixed_tau.ipynb / MLP_KS_linerr_trigger.ipynb,
so those notebooks and MLP_KS_paper_figures.ipynb pick the results up). Run from systems/ks:

    python run_overnight.py fixed5 fixed20 trace_trigger fixed10_seed1
    python run_overnight.py grid          (groups: grid = E2 tau x M grid, seed1 = E2 second seed for T1)

Each named run is skipped if its rollout.pt exists; a failing run is logged and the next one starts.
"""
import json
import os
import sys
import time
import traceback
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join("..", "..")))
import numpy as np
import torch

from uqcore.lightning_modules import RegressionModule
from uqcore.mlp import build_mlp
from uqcore.param_utils import build_param_layout
from uqcore import param_uncertainty as pun
from uqcore import uq_propagation as uqp
from uqcore import uq_lowrank as uqlr
from sys_utils import models as md
from sys_utils import model_utils as mu
from sys_utils import colab_legacy as cl

COLAB_MODEL_DIR = "Data/Trained Models/ks_N200_mlp_w256_h4_dt0.02_colab_rk45_leakyrelu0.01_paper-0.59286361"
D, DT, STATE_SHAPE = md.STATE_DIM, 0.02, (md.STATE_DIM,)
SCALING_FACTOR, STATE_STD, N_STEPS, M, L_LOCAL = 5.0, 0.1, 500, 50, 1
JACOBIAN_BACKEND = "vmap"
NUM_THREADS = int(os.environ.get("KS_THREADS", 16))   # override to run several runs side by side

# long-window configuration (appendix): natural-ish parameter scale, small state noise, t <= 50
LONG = dict(scaling=0.1, state_std=0.001, n_steps=2500)

# name -> run definition (scaling / state_std / n_steps default to the KS short config above)
RUNS = {
    "long_fixed10": dict(rule="fixed", tau=10, seed=0, **LONG),
    "long_coord_trigger": dict(rule="linerr", tol=0.2, q=0.9, measure="coord", seed=0, **LONG),
    # long-window controls for T1 (2026-11-30): is the trigger's gain the interval length or the adaptivity?
    "long_fixed30": dict(rule="fixed", tau=30, seed=0, **LONG),
    "long_fixed60": dict(rule="fixed", tau=60, seed=0, **LONG),
    "long_fixed120": dict(rule="fixed", tau=120, seed=0, **LONG),
    "fixed5": dict(rule="fixed", tau=5, seed=0),
    "fixed20": dict(rule="fixed", tau=20, seed=0),
    "fixed10_seed1": dict(rule="fixed", tau=10, seed=1),
    "trace_trigger": dict(rule="linerr", tol=0.2, q=0.9, measure="trace", seed=0),
    "coord_trigger_seed1": dict(rule="linerr", tol=0.2, q=0.9, measure="coord", seed=1),
    # 2026-12-03: E2 second seed for T1, E3 right side of the tau curve
    "fixed5_seed1": dict(rule="fixed", tau=5, seed=1),
    "fixed20_seed1": dict(rule="fixed", tau=20, seed=1),
    "long_fixed250": dict(rule="fixed", tau=250, seed=0, **LONG),
    "fixed80": dict(rule="fixed", tau=80, seed=0),   # E2: the nominal curves put the best tau near 80
    # 2026-12-04: E3 measured curve around the nominal pick (argmin 250, with eps <= 0.2: 160) and past it
    "long_fixed160": dict(rule="fixed", tau=160, seed=0, **LONG),
    "long_fixed500": dict(rule="fixed", tau=500, seed=0, **LONG),
    # 2026-12-05: trace-form trigger (tol 0.2, q 0.9) on both KS configurations
    "trace_trigger_seed1": dict(rule="linerr", tol=0.2, q=0.9, measure="trace", seed=1),
    "long_trace_trigger": dict(rule="linerr", tol=0.2, q=0.9, measure="trace", seed=0, **LONG),
    "long_fixed1000": dict(rule="fixed", tau=1000, seed=0, **LONG),    # brackets the KS long optimum (best so far: 500)
    # 2026-12-05: E2 left side of the tau curve (best fixed tau by |ln tr| is 5, the smallest run so far)
    "fixed2": dict(rule="fixed", tau=2, seed=0),
    "fixed1": dict(rule="fixed", tau=1, seed=0),
}
# E2 tau x M grid (claim 2), seed 0. M = 50 at tau = 5, 10, 20 already exist (fixed5, fixed20, the original fixed10).
GRID_TAUS, GRID_MS = [5, 10, 20, 50], [10, 25, 50, 100]
RUNS.update({f"grid_t{t}_M{m}": dict(rule="fixed", tau=t, seed=0, M=m) for t in GRID_TAUS for m in GRID_MS})
# shorthands on the command line: python run_overnight.py grid   /   seed1
GROUPS = {"grid": [f"grid_t{t}_M{m}" for m in GRID_MS for t in GRID_TAUS],          # small M first
          "seed1": ["fixed5_seed1", "fixed10_seed1", "fixed20_seed1", "coord_trigger_seed1"],
          "long_tail": ["long_fixed160", "long_fixed500"]}


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.join("Data", "uq_runs", "overnight.log"), "a") as f:
        f.write(line + "\n")


def cfg(r):
    return r.get("scaling", SCALING_FACTOR), r.get("state_std", STATE_STD), r.get("n_steps", N_STEPS)


def run_name(r):
    sc, sx, n = cfg(r)
    tail = f"_M{r.get('M', M)}_L{L_LOCAL}_seed{r['seed']}_colabIC_s{sc:g}_x{sx:g}_n{n}"
    if r["rule"] == "fixed":
        return f"fixed_tau{r['tau']}" + tail
    return f"linerr{r['tol']:g}q{r['q']:g}{'tr' if r['measure'] == 'trace' else ''}" + tail


def main(names):
    torch.set_num_threads(NUM_THREADS)
    os.makedirs(os.path.join("Data", "uq_runs"), exist_ok=True)
    model = build_mlp(D, negative_slope=0.01, **md.PAPER_MLP_CONFIG)
    lit, _ = mu.load_model(RegressionModule, model, COLAB_MODEL_DIR, dtype=torch.float64)
    theta_mean, theta_std = lit._param_stats
    layout = build_param_layout(lit)
    pun.recenter_model_at_recent_mean(lit, theta_mean, layout=layout)
    lit.eval()
    x0_np, ic_file = cl.colab_ic(prefer=("short",), verbose=False)
    x0 = torch.as_tensor(x0_np, dtype=torch.float64)

    for name in names:
        r = RUNS[name]
        rn = run_name(r)
        run_dir = os.path.join("Data", "uq_runs", rn)
        pt = os.path.join(run_dir, "rollout.pt")
        if os.path.exists(pt):
            log(f"{name}: exists, skipped ({pt})")
            continue
        os.makedirs(os.path.join(run_dir, "plots"), exist_ok=True)
        log(f"{name}: start -> {run_dir}")
        try:
            sc, sx, n_steps = cfg(r)
            sigma_theta = sc * theta_std.to(torch.float64)
            g = torch.Generator().manual_seed(r["seed"])      # same particles as the notebooks for the same seed
            m_run = r.get("M", M)
            x0p = x0.unsqueeze(0) + sx * torch.randn(m_run, D, generator=g, dtype=torch.float64)
            kw = dict(model=lit, x0_particles=x0p, sigma_theta=sigma_theta, n_steps=n_steps, n_local_samples=L_LOCAL,
                      out_dim=D, state_shape=STATE_SHAPE, layout=layout, propagate_fn=uqp.propagate_full_gaussian,
                      propagation_mode=uqp.PROPAGATION_MODE_FULL_GAUSSIAN, seed=r["seed"],
                      jacobian_backend=JACOBIAN_BACKEND, keep_resume_state=False, verbose=True, verbose_every=25)
            if r["rule"] == "fixed":
                kw.update(resample_rule="fixed", resample_every=r["tau"])
            else:
                kw.update(resample_rule="linerr", linerr_tol=r["tol"], linerr_quantile=r["q"], linerr_chunk=1,
                          linerr_measure=r["measure"], resample_every=0)
            t0 = time.perf_counter()
            with uqlr.PeakMemory() as pm:
                st = uqp.linearized_rollout(**kw)
            wall = time.perf_counter() - t0
            mu_hist, Sigma_hist, samples_hist = uqp.finalize_rollout_state(st)
            settings = dict(model=COLAB_MODEL_DIR, scaling=sc, state_std=sx, n_steps=n_steps, M=m_run,
                            L=L_LOCAL, seed=r["seed"], ic=f"colab ({ic_file} ensemble, ground truth at t = 0)",
                            jacobian_backend=JACOBIAN_BACKEND, threads=NUM_THREADS, script="run_overnight.py",
                            **{k: v for k, v in kw.items() if k in ("resample_rule", "resample_every", "linerr_tol",
                                                                   "linerr_quantile", "linerr_chunk", "linerr_measure")})
            out = dict(mu_hist=mu_hist, Sigma_hist=Sigma_hist, samples_hist=samples_hist, diag_hist=st["diag_hist"],
                       settings=settings, wall_s=wall, peak_gb=pm.peak_gb)
            ex = st.get("extras", {})
            for k in ("linerr_eps_hist", "linerr_eps_coord_hist", "linerr_eps_trace_hist"):
                if ex.get(k):
                    out[k] = torch.stack(ex[k])
            torch.save(out, pt)
            n_res = sum(1 for d in st["diag_hist"] if d.get("resampled"))
            json.dump(dict(settings=settings, wall_s=wall, peak_gb=pm.peak_gb, n_resamplings=n_res),
                      open(os.path.join(run_dir, "run_info.json"), "w"), indent=1)
            log(f"{name}: done in {wall / 3600:.2f} h, peak {pm.peak_gb:.1f} GB, {n_res} resamplings")
            del st, out
        except Exception:
            log(f"{name}: FAILED\n{traceback.format_exc()}")


if __name__ == "__main__":
    names = [n for a in sys.argv[1:] for n in GROUPS.get(a, [a])]
    bad = [n for n in names if n not in RUNS]
    if bad or not names:
        sys.exit(f"usage: python run_overnight.py <names or groups>\n  groups: {list(GROUPS)}\n  names: {' '.join(RUNS)}"
                 f"\n  (unknown: {bad})")
    main(names)
