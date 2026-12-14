# owner: Janice Adams
"""
KS long window (sigma_theta = 0.1 theta_std, 2500 steps): add tau = 1000 to the two nominal curves, appending to the
caches the notebooks read (MLP_KS_linerr_nominal_vs_tau / MLP_KS_crosscov_L_vs_tau section 5, and the KS paper figures):
  Data/linerr_nominal/curves_colabIC_s0.1_n2500.csv          (linearization error, point-mass intervals)
  Data/crosscov_L/curves_colabIC_s0.1_n2500_P01e-06.csv      (cross-cov loss, started at P0 = 0.001^2 I)
A tau already in a cache is skipped. Run from systems/ks:  python -u run_nominal_tau1000.py
KS short instead (5x theta_std, 500 steps, P0 = 0.1^2 I):  KS_CONFIG=short KS_NOMINAL_TAUS=15,30,50,120,160,250 python -u run_nominal_tau1000.py
KS_CC_RECOMPUTE_ALL=1: recompute the cross-cov curve for every tau already in its cache (new columns eps_coord_clip0,
lnr_coord_min, tr_F, tr_S of uq_coherence.crosscov_deficit_curves); the old cache is kept as *_before_clip0.csv.
  KS_CONFIG=short KS_CC_RECOMPUTE_ALL=1 python -u run_nominal_tau1000.py   (and KS_CONFIG=long)
"""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join("..", "..")))
import numpy as np, pandas as pd, torch
from uqcore.lightning_modules import RegressionModule
from uqcore.mlp import build_mlp
from uqcore.param_utils import build_param_layout
from uqcore import param_uncertainty as pun
from uqcore import uq_linerr as uql
from uqcore import uq_coherence as uqc
from sys_utils import models as md
from sys_utils import model_utils as mu
from sys_utils import colab_legacy as cl

COLAB_MODEL_DIR = "Data/Trained Models/ks_N200_mlp_w256_h4_dt0.02_colab_rk45_leakyrelu0.01_paper-0.59286361"
D, DT, STATE_SHAPE = md.STATE_DIM, 0.02, (md.STATE_DIM,)
CONFIGS = {   # name -> (parameter scaling, steps, initial state std, linearization cache, cross-cov cache)
    "long": (0.1, 2500, 0.001, "curves_colabIC_s0.1_n2500.csv", "curves_colabIC_s0.1_n2500_P01e-06.csv"),
    "short": (5.0, 500, 0.1, "curves_colabIC_s5_n500.csv", "curves_colabIC_s5_n500_P00.01.csv"),
}
SCALING, N_STEPS, STATE_STD, _lin, _cc = CONFIGS[os.environ.get("KS_CONFIG", "long")]
_default_taus = "" if os.environ.get("KS_CC_RECOMPUTE_ALL") == "1" else "1000"   # recompute-all: no new tau unless asked
TAUS_NEW = [int(t) for t in os.environ.get("KS_NOMINAL_TAUS", _default_taus).split(",") if t.strip()]
LIN_CSV = os.path.join("Data", "linerr_nominal", _lin)
CC_CSV = os.path.join("Data", "crosscov_L", _cc)
torch.set_num_threads(int(os.environ.get("KS_THREADS", 16)))

model = build_mlp(D, negative_slope=0.01, **md.PAPER_MLP_CONFIG)
lit, _ = mu.load_model(RegressionModule, model, COLAB_MODEL_DIR, dtype=torch.float64)
theta_mean, theta_std = lit._param_stats
layout = build_param_layout(lit)
pun.recenter_model_at_recent_mean(lit, theta_mean, layout=layout)
lit.eval()
sigma_theta = SCALING * theta_std.to(torch.float64)
x0_np, _ = cl.colab_ic(prefer=("short",), verbose=False)
x0 = torch.as_tensor(x0_np, dtype=torch.float64)

lin = pd.read_csv(LIN_CSV)
todo = [t for t in TAUS_NEW if t not in set(lin.tau)]
print(f"linearization curve: computing tau = {todo}", flush=True)
for tau in todo:
    t0 = time.perf_counter()
    new = uql.nominal_linerr_curves(lit, layout, sigma_theta, x0, N_STEPS, [tau], STATE_SHAPE, D, jacobian_backend="vmap")
    new["t"] = new.step * DT
    lin = pd.concat([lin, new], ignore_index=True); lin.to_csv(LIN_CSV, index=False)
    print(f"  tau = {tau}: {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

cc = pd.read_csv(CC_CSV)
if os.environ.get("KS_CC_RECOMPUTE_ALL") == "1":
    todo = sorted(set(int(t) for t in cc.tau) | set(TAUS_NEW))
    bak = CC_CSV.replace(".csv", "_before_clip0.csv")
    if not os.path.exists(bak): cc.to_csv(bak, index=False)
    cc = cc.iloc[0:0]                                            # replace every tau
else:
    todo = [t for t in TAUS_NEW if t not in set(cc.tau)]
print(f"cross-cov curve (P0 = {STATE_STD ** 2:g}): computing tau = {todo}", flush=True)
if todo:
    t0 = time.perf_counter()
    new, chk = uqc.crosscov_deficit_curves(lit, layout, sigma_theta, x0, N_STEPS, todo, STATE_SHAPE, D,
                                           jacobian_backend="vmap", var_frac=0.99, progress_every=250, P0=STATE_STD ** 2)
    new["t"] = new.step * DT
    pd.concat([cc, new], ignore_index=True).to_csv(CC_CSV, index=False)
    print(f"  done in {(time.perf_counter() - t0) / 60:.1f} min; check max rel diff {chk.max_rel_diff.max():.1e}", flush=True)
print("all done", flush=True)
