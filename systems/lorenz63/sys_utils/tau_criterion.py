# owner: Janice Adams
"""
Checks for choosing the Algorithm 3 resampling interval tau (revision R3.3 / R1.6 / R1.7), used by
MLP_Lorenz63_tau_criterion.ipynb. Everything here works on the saved UQ runs; no new rollouts.

Candidate trigger signals, per particle i at stored step t (samples_hist / local_cov_hist):
    flip_x, flip_theta, flip   analytic expected fraction of hidden units whose Leaky-ReLU sign changes
                               over the local Gaussian: mean over hidden units of Phi(-|m_u| / s_u), with
                               m_u the pre-activation at (x^i, theta_bar) and s_u^2 its linearized variance
                               from Sigma^i (flip_x), from diag(sigma_theta^2) (flip_theta: the floor that
                               resampling can't remove), or both (flip). Sigma^i_{x,theta} is not stored,
                               so x and theta are treated as independent -- the same assumption as the
                               Monte Carlo flip fraction in uqcore.uq_diagnostics (logged every 5 steps).
    local_tr                   tr(Sigma^i)
    r_avg, r_max               tr(C_b^{-1} Sigma^i) / d and lambda_max(C_b^{-1} Sigma^i), where C_b is the
                               covariance of the particle means (all M particles) at that step
  global, per step:
    w_over_b                   mean_i tr(Sigma^i) / tr(C_b)

Reference ("version B": linearization error accumulated since the last reset). Right after a reset,
particle j is a point x^j with theta ~ N(theta_bar, diag(sigma_theta^2)), which is exactly the
algorithm's own model of it. Rolling the full network k steps from x^j with N parameter draws gives the
true pushforward; it is compared with the algorithm's Gaussian (samples_hist[r+k, j],
local_cov_hist[r+k, j]):
    kl      KL( N(mu_true, S_true) || N(mu_lin, S_lin) )
    e_mu    Mahalanobis distance of mu_lin from mu_true under S_true
    wcov    sqrt(sum (lambda - 1)^2), lambda = generalized eigenvalues of (S_lin, S_true)
    slog    mean log lambda (signed: > 0 means the linearized covariance is too wide)
    rel_cov ||S_lin - S_true||_F / ||S_true||_F
    kl_floor  KL between the two halves of the parameter draws (Monte Carlo noise level)

Indexing (from uqcore.uq_propagation.linearized_rollout): index t of samples_hist / local_cov_hist is
the state after t steps; a resampling during step t-1 is stored at index t, so the reset indices are
0, tau, 2 tau, ... and their local covariances are zero. The covariance just before a reset is not
stored; the last stored one is at index r - 1 (tau - 1 steps of accumulation). The resampler permutes
particles (randperm of the pool), so lineage across a reset is not tracked; within one interval the
order is fixed, which is all this module needs.
"""

import json
import math
import os

import numpy as np
import pandas as pd
import torch
from scipy.linalg import eigh
from scipy.stats import spearmanr

from uqcore.uq_diagnostics import _mlp_layers

from . import revision_config as rc
from . import uq_scoring as us

OUT_DIR = "Data/tau_criterion"
SIGNAL_VERSION = 1
SIGNALS = ["flip", "flip_x", "flip_theta", "local_tr", "r_avg", "r_max"]
WINDOWS = {"growth (t<=2)": (0.0, 2.0), "late (t>2)": (2.0 + 1e-9, 1e9)}


# ---------------------------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------------------------
def load_rollout(folder):
    return torch.load(os.path.join(folder, "rollout.pt"), weights_only=False)


def tau_of(s):
    return s["resample_every"] if s["resample_every"] > 0 else np.inf


def reset_indices(s, T):
    """Stored indices right after a reset (point masses): 0, tau, 2 tau, ... <= T."""
    tau = s["resample_every"]
    return [0] if tau <= 0 else list(range(0, T + 1, tau))


def window_metrics(folder):
    p = os.path.join(folder, "metrics_info.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f).get("windows", {})


def run_table(variant="paper", **filters):
    """Algorithm 3 runs (find_uq_runs filters), with tau (inf = never), variant and window metrics."""
    df = rc.find_uq_runs(method="alg3", **filters)
    if df.empty:
        return df
    df = df.copy()
    df["variant"] = [rc.uq_variant(r) for r in df.to_dict("records")]
    if variant is not None:
        df = df[df["variant"] == variant]
    df = df.reset_index(drop=True)
    df["tau"] = df["resample_every"].where(df["resample_every"] > 0, np.inf).astype(float)
    w = pd.DataFrame([window_metrics(f) for f in df["folder"]])
    return pd.concat([df, w], axis=1).sort_values(["x0_name", "alpha", "M", "tau", "seed"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# model context (one per alpha)
# ---------------------------------------------------------------------------------------------
class ModelCtx:
    def __init__(self, alpha, model_dir=rc.MODEL_DIR, theta=rc.THETA):
        lit, theta_mean, theta_std, layout = rc.load_model(model_dir, theta)
        self.lit, self.layout, self.alpha = lit, layout, alpha
        self.theta_mean = theta_mean.to(torch.float64)
        self.sigma = rc.sigma_theta(theta_std, alpha).to(torch.float64)
        self.params = {k: v.detach() for k, v in lit.named_parameters()}
        self.units = {u.name: u for u in layout.units}
        self.sig2 = {n: (self.sigma[u.offset:u.offset + u.numel_real] ** 2).reshape(u.shape)
                     for n, u in self.units.items()}
        self.layers = _mlp_layers(lit)
        if self.layers is None:
            raise ValueError("model is not a supported Linear/LeakyReLU MLP")
        d = rc.D
        self.in_mean = torch.as_tensor(lit.input_mean, dtype=torch.float64).reshape(-1).expand(d).clone()
        self.in_std = torch.as_tensor(lit.input_std, dtype=torch.float64).reshape(-1).expand(d).clone()

    def unflatten(self, thetas):
        """(N, p) flat parameters -> {name: (N, *shape)}."""
        return {n: thetas[:, u.offset:u.offset + u.numel_real].reshape(thetas.shape[0], *u.shape)
                for n, u in self.units.items()}


_CTX = {}


def get_ctx(alpha):
    if alpha not in _CTX:
        _CTX[alpha] = ModelCtx(alpha)
    return _CTX[alpha]


# ---------------------------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------------------------
def _phi_tail(absm, var):
    sd = var.clamp_min(0).sqrt()
    p = 0.5 * torch.erfc(absm / sd.clamp_min(1e-300) / math.sqrt(2.0))
    return torch.where(sd > 0, p, torch.zeros_like(p))


@torch.no_grad()
def flip_probs(ctx, X, S):
    """Analytic flip fractions for particles X (P, d) with local covariances S (P, d, d) -> dict of (P,)."""
    s = ctx.in_std
    h = (X - ctx.in_mean) / s
    Cx = S / (s[:, None] * s[None, :])
    Ct = torch.zeros_like(Cx)
    acc = dict(flip_x=0.0, flip_theta=0.0, flip=0.0)
    n_units = 0
    for w_name, b_name, slope in ctx.layers:
        W = ctx.params[w_name]
        a = h @ W.T + (ctx.params[b_name] if b_name else 0.0)              # (P, o)
        if slope is None:                                                  # output layer
            break
        Cx = W @ Cx @ W.T                                                  # (P, o, o)
        direct = (h ** 2) @ ctx.sig2[w_name].T + (ctx.sig2[b_name] if b_name else 0.0)
        Ct = W @ Ct @ W.T + torch.diag_embed(direct)
        vx = Cx.diagonal(dim1=-2, dim2=-1)
        vt = Ct.diagonal(dim1=-2, dim2=-1)
        am = a.abs()
        acc["flip_x"] = acc["flip_x"] + _phi_tail(am, vx).sum(-1)
        acc["flip_theta"] = acc["flip_theta"] + _phi_tail(am, vt).sum(-1)
        acc["flip"] = acc["flip"] + _phi_tail(am, vx + vt).sum(-1)
        n_units += a.shape[-1]
        g = torch.where(a > 0, torch.ones_like(a), torch.full_like(a, slope))
        gg = g[:, :, None] * g[:, None, :]
        Cx, Ct = Cx * gg, Ct * gg
        h = torch.where(a > 0, a, slope * a)
    return {k: v / n_units for k, v in acc.items()}


@torch.no_grad()
def signals_at(ctx, Xt, Ct, idx):
    """All per-particle signals at one stored step, for the particles idx; plus the global w_over_b."""
    M, d = Xt.shape
    mc = Xt - Xt.mean(0)
    Cb = mc.T @ mc / M
    trb = float(Cb.trace())
    tr_loc = Ct.diagonal(dim1=-2, dim2=-1).sum(-1)
    w_over_b = float(tr_loc.mean()) / trb if trb > 0 else np.nan
    Cs = Ct[idx]
    Cb_reg = Cb + (1e-12 * trb / d + 1e-300) * torch.eye(d, dtype=Cb.dtype)
    try:
        Linv = torch.linalg.inv(torch.linalg.cholesky(Cb_reg))
        A = Linv @ Cs @ Linv.T
        ev = torch.linalg.eigvalsh(0.5 * (A + A.transpose(-1, -2)))
        r_avg, r_max = ev.sum(-1) / d, ev[:, -1]
    except RuntimeError:                                                   # degenerate cloud
        r_avg = r_max = torch.full((len(idx),), float("nan"), dtype=Xt.dtype)
    out = dict(local_tr=tr_loc[idx], r_avg=r_avg, r_max=r_max)
    out.update(flip_probs(ctx, Xt[idx], Cs))
    return {k: v.numpy() for k, v in out.items()}, w_over_b


def _signal_path(folder):
    return os.path.join(OUT_DIR, "signals", os.path.basename(os.path.normpath(folder)) + ".npz")


def run_signals(folder, n_sub=200, seed=0, overwrite=False):
    """
    Signals for every stored step of one run, on a fixed random subset of n_sub particle positions
    (C_b always uses all particles). Cached in Data/tau_criterion/signals/. Returns a dict:
        settings, t (T+1,), sub (P,), <signal> (T+1, P), w_over_b (T+1,),
        logged_flip_mean / logged_tr_w_over_b (T+1,) from diag_hist (nan where not logged).
    """
    path = _signal_path(folder)
    if os.path.exists(path) and not overwrite:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("version") == SIGNAL_VERSION and meta.get("n_sub") == n_sub and meta.get("seed") == seed:
            out = {k: z[k] for k in z.files if k != "meta"}
            out["settings"] = meta["settings"]
            return out
    roll = load_rollout(folder)
    s = roll["settings"]
    X = roll["samples_hist"].to(torch.float64)
    C = roll["local_cov_hist"].to(torch.float64)
    T1, M, d = X.shape
    sub = np.sort(np.random.default_rng(seed).choice(M, min(n_sub, M), replace=False))
    idx = torch.as_tensor(sub)
    ctx = get_ctx(s["alpha"])
    out = {k: np.empty((T1, len(sub))) for k in SIGNALS}
    out["w_over_b"] = np.empty(T1)
    for t in range(T1):
        sig, wb = signals_at(ctx, X[t], C[t], idx)
        for k in SIGNALS:
            out[k][t] = sig[k]
        out["w_over_b"][t] = wb
    # logged diagnostics: diag_hist[g] is global step g. flip_frac_mean is computed at the start of step
    # g (stored index g); tr_within / tr_between after it (stored index g + 1).
    lf, lw = np.full(T1, np.nan), np.full(T1, np.nan)
    for g, dg in enumerate(roll["diag_hist"]):
        if "flip_frac_mean" in dg and g < T1:
            lf[g] = dg["flip_frac_mean"]
        if dg.get("tr_between") and g + 1 < T1:
            lw[g + 1] = dg["tr_within"] / dg["tr_between"]
    out.update(t=np.arange(T1) * s["dt"], sub=sub, logged_flip_mean=lf, logged_tr_w_over_b=lw)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = dict(version=SIGNAL_VERSION, n_sub=n_sub, seed=seed, settings=s, folder=folder)
    np.savez_compressed(path, meta=json.dumps(meta), **out)
    out["settings"] = s
    return out


def end_of_interval(sig, q=0.9):
    """
    Per reset (r > 0): the signals at stored index r - 1 (the last stored step before the reset),
    q-quantile over particles (w_over_b is already global). DataFrame with one row per reset.
    """
    s = sig["settings"]
    T = len(sig["t"]) - 1
    rows = []
    for r in reset_indices(s, T):
        if r == 0:
            continue
        i = r - 1
        row = dict(reset=r, idx=i, t=sig["t"][i], w_over_b=sig["w_over_b"][i])
        row.update({k: float(np.nanquantile(sig[k][i], q)) for k in SIGNALS})
        rows.append(row)
    return pd.DataFrame(rows)


def window_mean(df, col, windows=WINDOWS):
    return {w: float(df.loc[(df["t"] >= a) & (df["t"] <= b), col].mean()) for w, (a, b) in windows.items()}


def signal_quantile_series(sig, q=0.9):
    """DataFrame over stored steps: q-quantile over particles of each signal, plus w_over_b."""
    d = {k: np.nanquantile(sig[k], q, axis=1) for k in SIGNALS}
    return pd.DataFrame(dict(t=sig["t"], w_over_b=sig["w_over_b"], **d))


def implied_intervals(sig, signal, h):
    """
    For every interval start r (a reset index) and every tracked particle: the first k >= 1 at which
    the particle's signal exceeds h, before the next reset (nan if it never does). For w_over_b (no
    per-particle value) one row per interval.
    """
    s = sig["settings"]
    T = len(sig["t"]) - 1
    starts = reset_indices(s, T)
    tau = s["resample_every"]
    rows = []
    for r in starts:
        end = min(T, r + tau - 1) if tau > 0 else T
        if end <= r:
            continue
        seg = sig[signal][r + 1:end + 1]                                  # k = 1 .. end - r
        if seg.ndim == 1:
            hit = np.nonzero(seg > h)[0]
            rows.append(dict(start=r, t_start=sig["t"][r], j=-1, k=float(hit[0] + 1) if hit.size else np.nan,
                             k_max=end - r))
            continue
        above = seg > h
        first = np.where(above.any(0), above.argmax(0) + 1, np.nan)
        for j, k in zip(sig["sub"], first):
            rows.append(dict(start=r, t_start=sig["t"][r], j=int(j), k=k, k_max=end - r))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# T1: signed spread error of the mixture against the MC reference
# ---------------------------------------------------------------------------------------------
def signed_spread(folder):
    """Per stored step: mean / min / max log generalized eigenvalue of (Sigma_hist, Sigma_ref)."""
    roll = load_rollout(folder)
    s = roll["settings"]
    ref_folder = rc.mc_dir(us.reference_settings(s))
    if not rc.run_exists(ref_folder):
        raise FileNotFoundError(f"no MC reference {ref_folder}")
    ref = us.reference_cache(ref_folder)
    S = roll["Sigma_hist"].numpy()
    n = min(len(S), ref["cov"].shape[0])
    rows = []
    for t in range(n):
        try:
            lam = eigh(0.5 * (S[t] + S[t].T), ref["cov"][t], eigvals_only=True)
            ll = np.log(np.clip(lam, 1e-300, None))
            rows.append(dict(t=t * s["dt"], slog=ll.mean(), log_lam_min=ll.min(), log_lam_max=ll.max()))
        except Exception:
            rows.append(dict(t=t * s["dt"], slog=np.nan, log_lam_min=np.nan, log_lam_max=np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# reference: linearization error accumulated since the last reset ("version B")
# ---------------------------------------------------------------------------------------------
def _chol(S, rel=1e-12):
    d = S.shape[-1]
    tr = S.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-300)
    return torch.linalg.cholesky(S + (rel * tr / d)[..., None, None] * torch.eye(d, dtype=S.dtype))


def _gauss_kl(m0, S0, m1, S1):
    """KL(N(m0, S0) || N(m1, S1)), batched over the leading dimension."""
    d = S0.shape[-1]
    L1, L0 = _chol(S1), _chol(S0)
    A = torch.cholesky_solve(S0, L1)
    dm = (m0 - m1).unsqueeze(-1)
    quad = (dm.transpose(-1, -2) @ torch.cholesky_solve(dm, L1)).reshape(-1)
    logdet1 = 2 * torch.log(L1.diagonal(dim1=-2, dim2=-1)).sum(-1)
    logdet0 = 2 * torch.log(L0.diagonal(dim1=-2, dim2=-1)).sum(-1)
    return 0.5 * (A.diagonal(dim1=-2, dim2=-1).sum(-1) + quad - d + logdet1 - logdet0)


def _moments(xs):
    """xs (P, N, d) -> mean (P, d), covariance (P, d, d)."""
    mu = xs.mean(1)
    xc = xs - mu[:, None]
    return mu, xc.transpose(-1, -2) @ xc / (xs.shape[1] - 1)


@torch.no_grad()
def compare_gaussians(x, mu_lin, S_lin):
    """True samples x (N, P, d) vs linearized N(mu_lin, S_lin) per particle -> dict of (P,) arrays."""
    xs = x.transpose(0, 1)
    mu_t, S_t = _moments(xs)
    half = xs.shape[1] // 2
    m_a, S_a = _moments(xs[:, :half])
    m_b, S_b = _moments(xs[:, half:2 * half])
    out = dict(kl=_gauss_kl(mu_t, S_t, mu_lin, S_lin), kl_floor=_gauss_kl(m_a, S_a, m_b, S_b))
    Lt = _chol(S_t)
    dm = (mu_lin - mu_t).unsqueeze(-1)
    out["e_mu"] = (dm.transpose(-1, -2) @ torch.cholesky_solve(dm, Lt)).reshape(-1).clamp_min(0).sqrt()
    Linv = torch.linalg.inv(Lt)
    A = Linv @ S_lin @ Linv.transpose(-1, -2)
    lam = torch.linalg.eigvalsh(0.5 * (A + A.transpose(-1, -2))).clamp_min(1e-300)
    out["wcov"] = ((lam - 1) ** 2).sum(-1).sqrt()
    out["slog"] = lam.log().mean(-1)
    out["tr_true"] = S_t.diagonal(dim1=-2, dim2=-1).sum(-1)
    out["rel_cov"] = (S_lin - S_t).flatten(1).norm(dim=1) / S_t.flatten(1).norm(dim=1).clamp_min(1e-300)
    return {k: v.numpy() for k, v in out.items()}


@torch.no_grad()
def interval_error(folder, n_particles=32, n_draws=2000, k_max_never=200, max_windows=None, seed=0,
                   with_signals=True):
    """
    Version-B linearization error for one run (paper variant only), with the candidate signals of the
    same particles at the same step. One row per (interval start r, k steps since the reset, particle).
    The parameter draws are shared by all particles and intervals (common random numbers).
    """
    from torch.func import functional_call, vmap

    roll = load_rollout(folder)
    s = roll["settings"]
    if s["method"] != "alg3" or rc.uq_variant(s) != "paper":
        raise ValueError("interval_error needs an Algorithm 3 run of the paper variant")
    X = roll["samples_hist"].to(torch.float64)
    C = roll["local_cov_hist"].to(torch.float64)
    T = X.shape[0] - 1
    M = X.shape[1]
    ctx = get_ctx(s["alpha"])
    tau = s["resample_every"]
    K = tau - 1 if tau > 0 else k_max_never
    starts = reset_indices(s, T)
    if max_windows is not None:
        starts = starts[:max_windows]
    g = torch.Generator().manual_seed(seed)
    thetas = ctx.theta_mean + ctx.sigma * torch.randn(n_draws, ctx.theta_mean.numel(), generator=g,
                                                      dtype=torch.float64)
    pdict = ctx.unflatten(thetas)
    lit = ctx.lit
    step = vmap(lambda prm, xx: functional_call(lit, prm, (xx,)), in_dims=(0, 0))
    rng = np.random.default_rng(seed)
    rows = []
    for r in starts:
        Kr = min(K, T - r)
        if Kr < 1:
            continue
        js = np.sort(rng.choice(M, min(n_particles, M), replace=False))
        jt = torch.as_tensor(js)
        x = X[r, jt].unsqueeze(0).expand(n_draws, -1, -1).contiguous()     # (N, P, d)
        for k in range(1, Kr + 1):
            x = step(pdict, x)
            i = r + k
            err = compare_gaussians(x, X[i, jt], C[i, jt])
            if with_signals:
                sig, wb = signals_at(ctx, X[i], C[i], jt)
            for n_, j in enumerate(js):
                row = dict(start=r, k=k, t=i * s["dt"], j=int(j))
                row.update({key: float(v[n_]) for key, v in err.items()})
                if with_signals:
                    row.update({key: float(v[n_]) for key, v in sig.items()})
                    row["w_over_b"] = wb
                rows.append(row)
    df = pd.DataFrame(rows)
    for key in ("x0_name", "alpha", "M", "seed"):
        df[key] = s[key]
    df["tau"] = tau_of(s)
    return df


def rank_correlations(df, err="kl", signals=SIGNALS + ["w_over_b"], by=None):
    """Spearman correlation of each signal with the error, overall or per group."""
    groups = [((), df)] if by is None else df.groupby(by)
    rows = []
    for key, g in groups:
        row = dict(zip(by, key if isinstance(key, tuple) else (key,))) if by else {}
        row["n"] = len(g)
        for sname in signals:
            ok = np.isfinite(g[sname]) & np.isfinite(g[err])
            row[sname] = spearmanr(g.loc[ok, sname], g.loc[ok, err]).statistic if ok.sum() > 10 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def threshold_for_error(df, signal, err="kl", target=0.1, band=1.5, by=None):
    """
    The signal level that corresponds to error ~ target: median signal over the rows with
    target / band <= err <= target * band (overall or per group). If one signal gives the same level
    in every group, a single threshold on it means a single error level.
    """
    sel = df[(df[err] >= target / band) & (df[err] <= target * band)]
    if by is None:
        return pd.DataFrame([dict(n=len(sel), level=sel[signal].median(),
                                  q25=sel[signal].quantile(0.25), q75=sel[signal].quantile(0.75))])
    out = sel.groupby(by)[signal].agg(n="size", level="median",
                                       q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75))
    return out.reset_index()


def onset_time(t, ratio, factor=2.0, hold=0.3, t_min=0.5):
    """First t >= t_min at which ratio > factor and stays above it for `hold` time units."""
    t, ratio = np.asarray(t), np.asarray(ratio)
    for i in np.nonzero((t >= t_min) & (ratio > factor))[0]:
        w = (t >= t[i]) & (t <= t[i] + hold)
        if np.all(ratio[w] > factor):
            return float(t[i])
    return np.nan


# ---------------------------------------------------------------------------------------------
# pilot: choose tau from an error tolerance, with single Gaussians along the nominal trajectory
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def nominal_trajectory(ctx, x0, n_steps):
    """Deterministic rollout with theta_bar from x0: (n_steps + 1, d)."""
    x = torch.as_tensor(x0, dtype=torch.float64).reshape(1, -1)
    traj = [x[0]]
    for _ in range(n_steps):
        x = ctx.lit(x)
        traj.append(x[0])
    return torch.stack(traj)


def pilot_curves(x0, alpha, n_steps=rc.N_STEPS, restart_every=50, k_max=150, n_draws=2000, seed=0,
                 jacobian_backend="loop"):
    """
    Linearization error of a single Gaussian started from a point mass (theta ~ N(theta_bar, sigma_theta^2))
    at restart points along the nominal theta_bar trajectory from x0 (every restart_every steps,
    t < n_steps * dt), propagated k = 1..k_max steps by the algorithm's first-order recursion
    (propagate_full_gaussian, i.e. Algorithm 1 / one Algorithm 3 component between resets) and by the
    full network with n_draws parameter draws. Returns one row per (restart, k) with
    kl, rel_cov, wcov, slog, e_mu, kl_floor.
    This is what Algorithm 3 particles see right after each reset, so tau can be read off it for an
    error tolerance eps without running Algorithm 3.
    """
    from torch.func import functional_call, vmap
    from uqcore import uq_propagation as uqp

    ctx = get_ctx(alpha)
    traj = nominal_trajectory(ctx, x0, n_steps + k_max)
    starts = np.arange(0, n_steps, restart_every)
    P = len(starts)
    pts = traj[torch.as_tensor(starts)].clone()                                  # (P, d)

    g = torch.Generator().manual_seed(seed)
    thetas = ctx.theta_mean + ctx.sigma * torch.randn(n_draws, ctx.theta_mean.numel(), generator=g,
                                                      dtype=torch.float64)
    pdict = ctx.unflatten(thetas)
    lit = ctx.lit
    step = vmap(lambda prm, xx: functional_call(lit, prm, (xx,)), in_dims=(0, 0))
    x = pts.unsqueeze(0).expand(n_draws, -1, -1).contiguous()                    # (N, P, d)

    mus, Sx, Sxt = pts.clone(), None, None
    rows = []
    for k in range(1, k_max + 1):
        with torch.no_grad():
            x = step(pdict, x)
        out = uqp.propagate_full_gaussian(model=lit, particles=mus, Sigma_x=Sx, Sigma_xtheta=Sxt,
                                          sigma_theta=ctx.sigma, out_dim=rc.D, state_shape=rc.STATE_SHAPE,
                                          layout=ctx.layout, jacobian_backend=jacobian_backend)
        mus, Sx, _, Sxt = out[:4]
        mus, Sx = mus.detach(), Sx.detach()
        Sxt = Sxt.detach() if isinstance(Sxt, torch.Tensor) else Sxt
        err = compare_gaussians(x, mus, Sx)
        for i in range(P):
            row = dict(start=int(starts[i]), t_start=starts[i] * rc.DT, k=k)
            row.update({key: float(v[i]) for key, v in err.items()})
            rows.append(row)
    df = pd.DataFrame(rows)
    df["x0_name_or_point"] = str(x0)
    df["alpha"] = alpha
    return df


def pilot_tau(curves, err="kl", eps=0.1):
    """
    Per restart: the largest k with error <= eps before it first exceeds eps (tau = first crossing - 1,
    at least 1; censored at k_max if never exceeded). Returns (per-restart DataFrame, summary dict) with
    the median over restarts as the pilot's tau.
    """
    k_max = int(curves["k"].max())
    rows = []
    for st, g in curves.sort_values("k").groupby("start"):
        over = g.loc[g[err] > eps, "k"]
        k_cross = int(over.iloc[0]) if len(over) else np.nan
        tau = max(k_cross - 1, 1) if np.isfinite(k_cross) else k_max
        rows.append(dict(start=st, t_start=g["t_start"].iloc[0], tau=tau, censored=not np.isfinite(k_cross)))
    per = pd.DataFrame(rows)
    summ = dict(err=err, eps=eps, tau_median=float(per["tau"].median()), tau_min=int(per["tau"].min()),
                tau_q25=float(per["tau"].quantile(0.25)), tau_q75=float(per["tau"].quantile(0.75)),
                tau_max=int(per["tau"].max()), frac_censored=float(per["censored"].mean()), k_max=k_max)
    return per, summ


# ---------------------------------------------------------------------------------------------
# cross-covariance error of the cropped reset: single particle, direct deficit recursion
# ---------------------------------------------------------------------------------------------
def crosscov_curves(x0, alpha, taus, n_steps=rc.N_STEPS, jacobian_backend="loop", per_interval=False, P0=None):
    """
    Error from zeroing the state-parameter cross-covariance every tau steps, for one particle on the
    nominal theta_bar trajectory from x0, with no resampling. Computed directly from the deficit recursion
    (no second "never zeroed" run needed). Per step t, with J_x, J_theta at the nominal point x_bar_t:

        L <- J_x L J_x^T + J_x D J_theta^T + J_theta D^T J_x^T          (state-cov deficit, uses old D)
        D <- J_x D                                                     (cross-cov deficit)
        S <- J_x S J_x^T + J_x C J_theta^T + J_theta C^T J_x^T + J_theta Sigma_theta J_theta^T
        C <- J_x C + J_theta Sigma_theta                               (S, C: the chopped run)
        if (t + 1) % tau == 0:  D <- D + C;  C <- 0                    (chop; same timing as
                                                                        linearized_rollout's crosscov_reset_every)

    per_interval=True: at each chop D <- C (the cross-cov this chop removes) and L <- 0 instead, so L is the cost of
    the MOST RECENT chop only, restarted at every chop (a sawtooth, like the linearization error); the S + L check
    then does not apply (max_rel_diff = NaN).

    P0: initial state covariance (scalar variance, (d,) variances or (d, d)); S starts at P0 instead of 0 in both the
    chopped and the never-zeroed copy. D and L are unchanged (to first order they do not depend on the state covariance);
    only the denominators change, so s_trace = ln tr(V + S + L) / tr(V + S) with V = the propagated P0, i.e. the loss
    relative to the TOTAL variance instead of the parameter-driven part only. P0 = None or 0: the point-mass start.

    starting from S = C = D = L = 0. Then S + L is the never-zeroed covariance (exact for the linearized
    method; checked against a run with no chops in the same pass). Per step t >= 1:
        r_k = generalized eigenvalues of (S + L, S),   s = mean_k ln r_k,   eps = max_k |ln r_k|
        s_trace = ln(tr(S + L) / tr S)                                   (variance-weighted, basis-free)
        lnc_c = ln((S + L)_cc / S_cc),   eps_coord = max_c |lnc_c|       (same form as the linearization ε)
    (s > 0: the chopped covariance is too narrow). eps saturates at O(1) after the first chop because of the
    thin direction of S; s_trace and eps_coord do not have a near-zero denominator.

    Returns (curves, checks):
        curves: DataFrame, one row per (tau, step): tau, step, t, s, eps, s_trace, eps_coord, lnr_1..lnr_d,
                lnc_1..lnc_d
        checks: DataFrame, one row per tau: max_t ||S + L - S_F||_F / ||S_F||_F
    """
    from uqcore.uq_coherence import generic_jacobians

    ctx = get_ctx(alpha)
    traj = nominal_trajectory(ctx, x0, n_steps)                                  # (n_steps + 1, d)
    Jx, Jt = generic_jacobians(ctx.lit, ctx.layout, rc.STATE_SHAPE, rc.D, traj[:-1], backend=jacobian_backend)
    Jx, Jt = Jx.to(torch.float64), Jt.to(torch.float64)                          # (T, d, d), (T, d, p)
    sig = ctx.sigma.to(torch.float64)
    JtS = Jt * sig.square()                                                      # J_theta Sigma_theta
    Q = (Jt * sig) @ (Jt * sig).transpose(-1, -2)                                # J_theta Sigma_theta J_theta^T
    T, d, p = Jt.shape

    def sym(A):
        return 0.5 * (A + A.T)

    if P0 is None:
        S0 = torch.zeros(d, d, dtype=torch.float64)
    else:
        P = torch.as_tensor(P0, dtype=torch.float64)
        S0 = P if P.ndim == 2 else torch.diag(P.expand(d).clone()) if P.ndim == 1 else P * torch.eye(d, dtype=torch.float64)

    def run(tau):
        S = S0.clone(); C = torch.zeros(d, p, dtype=torch.float64)
        L = torch.zeros(d, d, dtype=torch.float64); Dd = torch.zeros(d, p, dtype=torch.float64)
        S_hist, L_hist = [S.clone()], [L.clone()]
        for t in range(T):
            A, B = Jx[t], Jt[t]
            ADB = A @ (Dd @ B.T)
            L = sym(A @ L @ A.T + ADB + ADB.T)
            Dd = A @ Dd
            ACB = A @ (C @ B.T)
            S = sym(A @ S @ A.T + ACB + ACB.T + Q[t])
            C = A @ C + JtS[t]
            if tau and (t + 1) % tau == 0:
                if per_interval:
                    Dd = C.clone(); L = torch.zeros_like(L)
                else:
                    Dd = Dd + C
                C = torch.zeros_like(C)
            S_hist.append(S.clone()); L_hist.append(L.clone())
        return torch.stack(S_hist).numpy(), torch.stack(L_hist).numpy()

    S_F, _ = run(0)                                                              # never zeroed
    rows, checks = [], []
    for tau in taus:
        S_Z, L = run(int(tau))
        num = np.linalg.norm(S_Z + L - S_F, axis=(1, 2))
        den = np.linalg.norm(S_F, axis=(1, 2))
        checks.append(dict(tau=int(tau), max_rel_diff=(float("nan") if per_interval else float(np.max(num[1:] / den[1:])))))
        for t in range(1, T + 1):
            lam = eigh(S_Z[t] + L[t], S_Z[t], eigvals_only=True)
            lnr = np.log(np.clip(lam, 1e-300, None))
            SL = S_Z[t] + L[t]
            lnc = np.log(np.clip(np.diag(SL), 1e-300, None) / np.clip(np.diag(S_Z[t]), 1e-300, None))
            row = dict(tau=int(tau), step=t, t=t * rc.DT, s=float(lnr.mean()), eps=float(np.abs(lnr).max()),
                       s_trace=float(np.log(np.trace(SL) / np.trace(S_Z[t]))), eps_coord=float(np.abs(lnc).max()))
            row.update({f"lnr_{k + 1}": float(v) for k, v in enumerate(lnr)})
            row.update({f"lnc_{k + 1}": float(v) for k, v in enumerate(lnc)})
            rows.append(row)
    curves = pd.DataFrame(rows)
    curves["x0"] = str(x0)
    curves["alpha"] = alpha
    return curves, pd.DataFrame(checks)
