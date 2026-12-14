# owner: Janice Adams
"""
Shared settings for the Lorenz-63 revision runs (MC references, UQ ablations / sweeps, plots), so
the notebooks can't drift apart. Import in a notebook with

    from sys_utils import revision_config as rc
    lit, theta_mean, theta_std, layout = rc.load_model()
    sigma = rc.sigma_theta(theta_std)               # ALPHA * theta_std

Override defaults locally for an experiment (e.g. rc.RMP | dict(resample_every=40)) rather than
editing this file; every run records the settings it actually used in its run_info.json, and run
folders are named by a hash of those settings, so changing a default here never overwrites results.
"""

import contextlib
import copy
import io
import os

import numpy as np
import torch

from uqcore.lightning_modules import RegressionModule
from uqcore.mlp import build_mlp
from uqcore.param_utils import build_param_layout
from uqcore import param_uncertainty as pun
from uqcore.run_registry import run_dir, run_exists, find_runs  # noqa: F401

from . import model_utils as mu
from . import models as md

# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------
MODELS_DIR = "Data/Trained Models"
# Two models (2026-11-30: the revision uses MODEL_COLAB; decision 1 of the numerics evidence plan).
# MODEL_NEW: min_lr 1e-4, weight decay 0, train_seed 2 (sweep wd0_v1; the middle of its 3 seeds by rollout
#   accuracy). theta_std mean 2.43e-4, used with ALPHA = 1. All runs before 2026-11-30 used this model.
# MODEL_COLAB: the first submission's Colab model (model-0.68606127, imported by
#   MLP_Lorenz63_import_colab_model.ipynb). theta_std mean 1.285e-6 (paper Table 2), used with ALPHA = 100
#   (the paper's scaling factor). Its final weights are within 1.2 std of the tracked mean, so
#   "recentered" and "final" theta_bar are practically the same.
# Run folders, MC references and scores carry the model in their settings (and model_tag in their names),
# so runs of the two models never collide. To go back to the old model, set MODEL_DIR = MODEL_NEW.
MODEL_NEW = "l63_mlp_w64_h3_dt0.01_original_leakyrelu0.01_train115fe6"
MODEL_COLAB = "l63_mlp_w64_h3_dt0.01_colab_leakyrelu0.01_paper-0.68606127"
MODEL_DIR = MODEL_COLAB
THETA = "recentered"          # theta_bar: "recentered" (mean over the tracked epochs) or "final" (last weights)
DT = 0.01
D = md.STATE_DIM
STATE_SHAPE = (D,)
LYAP_EXP = 0.902              # largest Lyapunov exponent (paper)
T_LYAP = 1.0 / LYAP_EXP       # ~1.11
T_PRED = np.log(100.0) / LYAP_EXP   # predictability horizon ~5.11 (100x error growth)

# ---------------------------------------------------------------------------------------------
# initial distribution p0(x, theta)
# ---------------------------------------------------------------------------------------------
ALPHA = 100.0 if MODEL_DIR == MODEL_COLAB else 1.0   # sigma_theta = ALPHA * theta_std (paper: 100 on the Colab model)
STATE_STD = 1e-3              # std of each initial-state component (paper: 1e-3)

# initial-state means. A and B are initial points of the evaluation set
# (Data/Datasets/eval/l63_eval_n100_seed2027_steps1000_dt0.01_burn5.npz, i.e. on the attractor):
#   A: trajectory 14, the median closest approach to the origin before T_p (typical);
#   B: trajectory 59, the closest approach to the saddle at the origin within 2 time units (stress case:
#      the ensemble splits between the two lobes almost immediately).
X0 = {
    "A": [-5.3731277713252705, -8.656601430602466, 15.684790922931397],
    "B": [-0.03806174258002801, -0.07451047366597226, 6.344824029863526],
    "colab": [13.4299, 17.4216, 28.9021],     # original Colab rollout test (t = 11), 4 decimals
}
X0_MAIN = ["A", "B", "colab"]   # main comparison; ablations / sweeps use X0_ABLATION
X0_ABLATION = "A"

# ---------------------------------------------------------------------------------------------
# rollouts
# ---------------------------------------------------------------------------------------------
N_STEPS = 600                 # 6 time units ~ 5.4 T_L, past T_p ~ 5.11 (511 steps)

MC = dict(
    S_ref=100_000,            # reference (ground truth for every metric)
    seed_ref=1,
    seed_rep=2,               # independent replicate: MC noise floor; its first N particles = MC with N
    S_decomp=10_000,          # theta-only / x0-only runs (variance decomposition)
    S_alpha=20_000,           # alpha-sweep references
    alphas=[round(f * ALPHA, 10) for f in (0.1, 0.3, 1.0, 3.0, 10.0)],   # 0.1x to 10x the main scaling
    chunk_size=5000,
    nested_K=1000,            # nested MC (law-of-total-variance split): K parameter draws ...
    nested_J=100,             # ... x J initial-state draws each
)
MC_DIR = "Data/Datasets/mc_ensembles"
MC_CODE_VERSION = 1           # bump when the MC code changes in a way that changes results

RMP = dict(M=1000, L=1, resample_every=20)     # Algorithm 3 defaults (L = 1: one sample per Gaussian)
UQ_DIR = "Data/UQ runs"
UQ_CODE_VERSION = 1           # bump when the propagation code changes in a way that changes results

# experiment grids (see the run_uq sweeps notebook)
UQ_SEEDS_MAIN = [0, 1, 2, 3, 4]
MS_MAIN = [1000, 100]                # particle counts in the main comparison
UQ_SEEDS = [0, 1, 2, 3, 4]
TAUS = [1, 2, 5, 10, 20, 40, 80, 0]    # 0 = never resample
MS = [10, 30, 100, 300, 1000]
MS_SMALL = [1, 2, 3, 5]               # small-M group (M < 10)
TAUS_SMALL = [20]                    # its resampling intervals (rc.TAUS for the full grid)
TAUS_ABLATION = [10, 20, 40, 80]
M_ABLATION = 100
MS_ABLATION = [100, 1000]
ALPHAS_UQ = [round(f * ALPHA, 10) for f in (0.1, 0.3, 3.0, 10.0)]   # scaling sweep (ALPHA itself is the main configuration)
UQ_SEEDS_ALPHA = [0, 1, 2]
# linearization-error resampling trigger (uqcore/uq_linerr.py): resample when the LINERR["quantile"]-quantile
# over particles of the predicted per-particle variance error eps exceeds LINERR["tol"]
LINERR = dict(tol=0.2, quantile=0.9)      # tol 0.2: the a-priori tolerance used on KS (was 0.1 before 2026-11-30)


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def model_tag(model_dir=MODEL_DIR):
    """Short id for folder names, e.g. 'train534e9d' / 'paper-0.68606127'."""
    return model_dir.rsplit("_", 1)[-1]


def parse_desc(folder):
    """desc.txt ('Model: key:value; ...') -> dict of strings."""
    with open(os.path.join(folder, "desc.txt")) as f:
        text = f.read().strip()
    text = text[len("Model: "):] if text.startswith("Model: ") else text
    out = {}
    for item in text.split("; "):
        k, _, v = item.partition(":")
        out[k.strip()] = v.strip()
    return out


def load_model(model_dir=MODEL_DIR, theta=THETA):
    """
    Load a trained model (float64, eval mode). With theta="recentered" the weights are set to
    theta_mean (the theta_bar used everywhere downstream).
    Returns (lit_module, theta_mean, theta_std, layout).
    """
    folder = os.path.join(MODELS_DIR, model_dir)
    desc = parse_desc(folder)
    model = build_mlp(D, width=int(desc["width"]), n_hidden=int(desc["n_hidden"]),
                      negative_slope=float(desc["negative_slope"]))
    with contextlib.redirect_stdout(io.StringIO()):
        lit, _ = mu.load_model(RegressionModule, model, folder, dtype=torch.float64)
    lit.eval()
    theta_mean, theta_std = lit._param_stats
    if theta_mean is None:
        raise RuntimeError(f"{folder} has no parameter statistics")
    layout = build_param_layout(lit)
    if theta == "recentered":
        pun.recenter_model_at_recent_mean(lit, theta_mean, layout=layout)
    elif theta != "final":
        raise ValueError(f"theta must be 'recentered' or 'final', got {theta!r}")
    return lit, theta_mean.to(torch.float64), theta_std.to(torch.float64), layout


def sigma_theta(theta_std, alpha=ALPHA):
    return alpha * theta_std


def x0_mean(name):
    return torch.tensor(X0[name], dtype=torch.float64)


def mc_settings(x0_name, source="both", alpha=ALPHA, S=None, seed=None, n_steps=N_STEPS,
                state_std=STATE_STD, model_dir=MODEL_DIR, theta=THETA):
    """
    Everything that determines an MC run's result. source: "both" (x0 and theta random),
    "theta" (theta random, x0 fixed at its mean) or "x0" (x0 random, theta fixed at theta_bar).
    """
    if source not in ("both", "theta", "x0"):
        raise ValueError(f"source must be 'both', 'theta' or 'x0', got {source!r}")
    return dict(kind="mc", code_version=MC_CODE_VERSION, model_dir=model_dir, theta=theta,
                x0_name=x0_name, x0=list(X0[x0_name]), state_std=float(state_std), alpha=float(alpha),
                source=source, S=int(S if S is not None else MC["S_ref"]),
                seed=int(seed if seed is not None else MC["seed_ref"]), n_steps=int(n_steps), dt=DT)


def mc_dir(settings):
    if settings.get("source") == "nested":
        s = settings
        return run_dir(MC_DIR, f"mc_{model_tag(s['model_dir'])}_{s['x0_name']}_a{s['alpha']:g}_nested"
                               f"K{s['nested_K']}xJ{s['nested_J']}_seed{s['seed']}", s)
    return _mc_dir(settings)


def mc_nested_settings(x0_name, K=None, J=None, alpha=ALPHA, seed=None, n_steps=N_STEPS,
                       state_std=STATE_STD, model_dir=MODEL_DIR, theta=THETA):
    """Nested MC: K parameter draws x J initial-state draws each (S = K * J)."""
    K = int(K if K is not None else MC["nested_K"])
    J = int(J if J is not None else MC["nested_J"])
    s = mc_settings(x0_name, source="both", alpha=alpha, S=K * J, seed=seed, n_steps=n_steps,
                    state_std=state_std, model_dir=model_dir, theta=theta)
    s.update(source="nested", nested_K=K, nested_J=J)
    return s


def _mc_dir(settings):
    s = settings
    prefix = (f"mc_{model_tag(s['model_dir'])}_{s['x0_name']}_a{s['alpha']:g}_{s['source']}"
              f"_S{s['S']}_seed{s['seed']}")
    return run_dir(MC_DIR, prefix, s)


def find_mc_runs(model_dir="current", **filters):
    """MC runs on disk. model_dir: "current" (MODEL_DIR, the default), a model folder name, or None (all models)."""
    if model_dir is not None:
        filters["model_dir"] = MODEL_DIR if model_dir == "current" else model_dir
    return find_runs(MC_DIR, kind="mc", **filters)


# ---------------------------------------------------------------------------------------------
# UQ runs (Algorithm 1 / Algorithm 3 and the ablation variants)
# ---------------------------------------------------------------------------------------------
def uq_settings(x0_name, method="alg3", M=None, L=None, resample_every=None, crosscov_reset_every=0,
                cov_reset_every=0, neglect_crosscov=False, seed=0, alpha=ALPHA, n_steps=N_STEPS,
                state_std=STATE_STD, model_dir=MODEL_DIR, theta=THETA, resample_rule="fixed",
                linerr_tol=None, linerr_quantile=None, track_linerr=False, track_coh=False, linerr_measure="coord"):
    """
    Everything that determines a UQ run's result.
    method "alg1": single Gaussian (M = 1, no resampling; seed irrelevant, fixed to 0).
    method "alg3": Resampled Moment Propagation with M particles, L local samples, resampling every
    resample_every steps (0 = never) and the optional reset variants:
        crosscov_reset_every : zero only the cross-covariance every k steps, no resampling (variant c)
        cov_reset_every      : zero local covariance and cross-covariance every k steps, no resampling (e)
        neglect_crosscov     : cross-covariance ignored throughout (3D)
    resample_rule "linerr": resample when the linerr_quantile-quantile over particles of the predicted
    variance error eps exceeds linerr_tol (defaults LINERR); resample_every is then a backstop (0 = none).
    linerr_measure: the trigger's error measure, "coord" (max over coordinates; default) or "trace"
    (|ln(tr(Sigma + E) / tr Sigma)|); stored (and in the variant name, suffix 'tr') only when "trace".
    track_linerr (with the fixed rule): record eps without changing the schedule.
    track_coh: also record the per-particle cross-covariance ("coherence") error of the local covariances
    (uqcore/uq_coherence.py; diagnostic only, the schedule is unchanged).
    The new keys are only stored when not at their defaults, so existing runs keep their folders.
    """
    if method == "alg1":
        M, L, resample_every, seed = 1, 1, 0, 0
        crosscov_reset_every, cov_reset_every, neglect_crosscov = 0, 0, False
    elif method != "alg3":
        raise ValueError(f"method must be 'alg1' or 'alg3', got {method!r}")
    if resample_rule not in ("fixed", "linerr"):
        raise ValueError(f"resample_rule must be 'fixed' or 'linerr', got {resample_rule!r}")
    if linerr_measure not in ("coord", "trace"):
        raise ValueError(f"linerr_measure must be 'coord' or 'trace', got {linerr_measure!r}")
    if linerr_measure == "trace" and resample_rule != "linerr":
        raise ValueError("linerr_measure='trace' only changes the linerr trigger (both measures are logged anyway)")
    if method == "alg1" and (resample_rule != "fixed" or track_linerr or track_coh):
        raise ValueError("linearization-error options apply to method='alg3' only")
    extra = {}
    if resample_rule == "linerr":
        extra.update(resample_rule="linerr",
                     linerr_tol=float(linerr_tol if linerr_tol is not None else LINERR["tol"]),
                     linerr_quantile=float(linerr_quantile if linerr_quantile is not None else LINERR["quantile"]))
        if linerr_measure == "trace":
            extra.update(linerr_measure="trace")
        if resample_every is None:
            resample_every = 0                  # no backstop unless asked for
    elif track_linerr:
        extra.update(track_linerr=True,
                     linerr_quantile=float(linerr_quantile if linerr_quantile is not None else LINERR["quantile"]))
    if track_coh:
        extra.update(track_coh=True)
    return dict(**_uq_base(x0_name, method, M, L, resample_every, crosscov_reset_every, cov_reset_every,
                           neglect_crosscov, seed, alpha, n_steps, state_std, model_dir, theta), **extra)


def _uq_base(x0_name, method, M, L, resample_every, crosscov_reset_every, cov_reset_every, neglect_crosscov,
             seed, alpha, n_steps, state_std, model_dir, theta):
    return dict(kind="uq", code_version=UQ_CODE_VERSION, model_dir=model_dir, theta=theta,
                x0_name=x0_name, x0=list(X0[x0_name]), state_std=float(state_std), alpha=float(alpha),
                method=method, M=int(M if M is not None else RMP["M"]), L=int(L if L is not None else RMP["L"]),
                resample_every=int(resample_every if resample_every is not None else RMP["resample_every"]),
                crosscov_reset_every=int(crosscov_reset_every), cov_reset_every=int(cov_reset_every),
                neglect_crosscov=bool(neglect_crosscov), seed=int(seed), n_steps=int(n_steps), dt=DT)


def uq_variant(settings):
    """Short label of the reset variant: paper / xcreset<k> / covreset<k> / neglect / alg1 /
    linerr<tol>q<quantile> (error-triggered resampling); '-trk' marks fixed-tau runs that also track eps,
    '-coh' runs that track the cross-covariance error."""
    s = settings
    coh = "-coh" if s.get("track_coh") else ""
    if s.get("resample_rule", "fixed") == "steps":                 # piecewise schedule: resets at listed steps
        return f"sched{s.get('schedule', '')}" + coh
    if s.get("resample_rule", "fixed") == "linerr":
        return (f"linerr{s['linerr_tol']:g}q{s['linerr_quantile']:g}"
                + ("tr" if s.get("linerr_measure", "coord") == "trace" else "") + coh)
    base = _uq_variant_base(s)
    return base + ("-trk" if s.get("track_linerr") else "") + coh


def _uq_variant_base(s):
    if s["method"] == "alg1":
        return "alg1"
    if s["neglect_crosscov"]:
        return "neglect"
    if s["cov_reset_every"]:
        return f"covreset{s['cov_reset_every']}"
    if s["crosscov_reset_every"]:
        return f"xcreset{s['crosscov_reset_every']}"
    return "paper"


def uq_dir(settings):
    s = settings
    tau = s["resample_every"] if s["resample_every"] else "inf"
    prefix = (f"uq_{model_tag(s['model_dir'])}_{s['x0_name']}_a{s['alpha']:g}_{uq_variant(s)}"
              f"_M{s['M']}_L{s['L']}_tau{tau}_seed{s['seed']}")
    return run_dir(UQ_DIR, prefix, s)


def find_uq_runs(model_dir="current", **filters):
    """UQ runs on disk. model_dir: "current" (MODEL_DIR, the default), a model folder name, or None (all models)."""
    if model_dir is not None:
        filters["model_dir"] = MODEL_DIR if model_dir == "current" else model_dir
    return find_runs(UQ_DIR, kind="uq", **filters)
