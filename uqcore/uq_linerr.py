# owner: Janice Adams
"""
Linearization-error tracking for Algorithm 3 (Resampled Moment Propagation) on Leaky-ReLU MLPs.

Predicts, without any Monte Carlo, how far each particle's linearized local covariance Sigma^i_t has
drifted from the covariance the full network would give, and turns it into a resampling trigger.
Derivation and validation: systems/toy_mlp/MLP_linearization_error_check.ipynb (sections 7-10).

Per particle, between resets (E_0 = 0 at every reset):

    E_{t+1}         = J E_Delta J^T + Q_t               (state block, d x d)
    E_{x,theta,t+1} = J_x E_{x,theta,t} + K_theta        (cross block, d x p; theta-theta block stays 0)
    Q_t             = J K^T + K J^T + V,   J = [J_x  J_theta],  K = [K_x  K_theta]

with the switching (kink-crossing) part of the one-step linearization error

    K = Cov(R_sw, (dx, dtheta)) ~= sum_l B_l diag(c_l) G_l Sigma_Delta      (Stein's lemma)
    c_lj = -(1 - alpha) sgn(abar_lj) Phi(-m_lj)          expected slope - frozen slope
    V   ~= sum_l B_l diag(Var e_l) B_l^T                 overshoot variance, neuron correlations neglected
    m_lj = |abar_lj| / s_lj,   s_lj^2 = g_lj Sigma_Delta g_lj^T   margin of hidden neuron j in layer l

(G_l = d a_l / d(x, theta), B_l = d y / d h_l, at the particle's mean with theta_bar). The multilinear
part of the error (R_ml) is dropped: it is negligible for the Lorenz-63 model (notebook section 8).

Per-particle error measure, from the state covariance after the step:

    eps^i_t = max_c | ln( (Sigma^i_t + E^i_t)_cc / (Sigma^i_t)_cc ) |,   inf if (Sigma + E)_cc <= 0

Cost: G_l is never formed. Forward-mode tangents along the d state directions and the d rows of
Sigma_{x,theta}, n x n products for the Sigma_theta part of s^2, and one backward pass seeded with
B_l diag(c_l) for K_theta. Largest arrays are (M, d, p), like Sigma_{x,theta}; storing E doubles the
per-particle covariance memory. Particles are processed in chunks (chunk=...) to bound working memory: each
particle in a chunk needs ~6-7 temporary (d, p) arrays (for KS, d = 200: ~3 GB per particle), so use
chunk=1 for large d x p. E_x,theta is advanced in place (one (M, d, p) block, not two).

Scope: models whose network is an nn.Sequential of Linear / LeakyReLU layers with one shared negative
slope and a linear output layer (uqcore.mlp.MLP), optionally wrapped in a RegressionModule with fixed
input normalization (handled exactly: the normalization is a diagonal affine map). Dense
Sigma_{x,theta} only (not the low-rank mode).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from .param_utils import ParamLayout
from .uq_diagnostics import _mlp_layers


# ---------------------------------------------------------------------------
# Model description
# ---------------------------------------------------------------------------

class MLPSpec:
    """Weights, biases, flat-parameter slices and normalization of a Leaky-ReLU MLP, at theta_bar."""

    def __init__(self, model: torch.nn.Module, layout: ParamLayout, dtype: torch.dtype, device: torch.device):
        layers = _mlp_layers(model)
        if layers is None:
            raise ValueError("linearization-error tracking needs an nn.Sequential MLP of Linear / LeakyReLU "
                             "layers (uqcore.mlp.MLP), optionally inside a RegressionModule.")
        slopes = {s for (_, _, s) in layers[:-1]}
        if len(slopes) != 1 or None in slopes or layers[-1][2] is not None:
            raise ValueError("need Leaky ReLU after every hidden Linear (one shared slope) and a linear output layer.")
        self.alpha = float(slopes.pop())
        named = dict(model.named_parameters())
        units = {u.name: u for u in layout.units}
        self.p = int(layout.num_real_params)
        self.W: List[Tensor] = []
        self.b: List[Tensor] = []
        self.w_slice: List[slice] = []
        self.b_slice: List[Optional[slice]] = []
        for wname, bname, _ in layers:
            W = named[wname].detach().to(device=device, dtype=dtype)
            self.W.append(W)
            u = units[wname]
            if u.numel_real != W.numel():
                raise ValueError("complex parameters are not supported here.")
            self.w_slice.append(slice(u.offset, u.offset + u.numel_real))
            if bname is None:
                self.b.append(torch.zeros(W.shape[0], device=device, dtype=dtype))
                self.b_slice.append(None)
            else:
                self.b.append(named[bname].detach().to(device=device, dtype=dtype))
                ub = units[bname]
                self.b_slice.append(slice(ub.offset, ub.offset + ub.numel_real))
        self.H = len(self.W) - 1                          # number of hidden layers
        d = self.W[0].shape[1]
        self.d = d
        mu = getattr(model, "input_mean", None)
        sd = getattr(model, "input_std", None)
        self.mu_in = (torch.zeros(d) if mu is None else mu.detach().double().reshape(-1).expand(d)).to(device=device, dtype=dtype).clone()
        self.s_in = (torch.ones(d) if sd is None else sd.detach().double().reshape(-1).expand(d)).to(device=device, dtype=dtype).clone()
        if self.W[-1].shape[0] != d:
            raise ValueError("output dimension must equal the state dimension.")


# ---------------------------------------------------------------------------
# One step: Jacobians and the switching defect, batched over particles
# ---------------------------------------------------------------------------

def _phi(x: Tensor) -> Tensor:
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def jacobians_and_defect(spec: MLPSpec, x: Tensor, Sx: Tensor, Sxt: Tensor, s2: Tensor) -> Dict[str, Tensor]:
    """
    For a chunk of particles: x (m, d), Sx (m, d, d), Sxt (m, d, p) in physical coordinates, s2 (p,)
    parameter variances. Returns physical-coordinate Jx (m, d, d), Jt (m, d, p), Kx (m, d, d),
    Kt (m, d, p), V (m, d, d), and min_margin (m,).
    """
    W, b, H, a_ = spec.W, spec.b, spec.H, spec.alpha
    m_, d = x.shape
    s = spec.s_in
    # normalized coordinates (the network sees (x - mu) / s and its output is denormalized by s)
    xn = (x - spec.mu_in) / s
    Sxn = Sx / (s[:, None] * s[None, :])
    Sxtn = Sxt / s[None, :, None]

    # mean pass: layer inputs hbar[l] (hbar[0] = x), pre-activations, slopes
    hbar, abar, D = [xn], [], []
    h = xn
    for l in range(H):
        a = h @ W[l].T + b[l]
        abar.append(a)
        Dl = torch.where(a > 0, torch.ones_like(a), torch.full_like(a, a_))
        D.append(Dl)
        h = Dl * a
        hbar.append(h)

    # downstream maps: A[l] = dy/da_l (A[H] = I), B[l] = dy/dh_l (hidden l)
    A: List[Optional[Tensor]] = [None] * (H + 1)
    B: List[Optional[Tensor]] = [None] * H
    A[H] = torch.eye(d, device=x.device, dtype=x.dtype).expand(m_, d, d)
    for l in range(H - 1, -1, -1):
        B[l] = A[l + 1] @ W[l + 1]                                   # (m, d, n_l)
        A[l] = B[l] * D[l][:, None, :]

    # output Jacobians (normalized)
    Jxn = A[0] @ W[0]
    Jtn = torch.zeros(m_, d, spec.p, device=x.device, dtype=x.dtype)
    for l in range(H + 1):
        Jtn[:, :, spec.w_slice[l]] = torch.einsum("mok,mc->mokc", A[l], hbar[l]).reshape(m_, d, -1)
        if spec.b_slice[l] is not None:
            Jtn[:, :, spec.b_slice[l]] = A[l]

    # switching defect (normalized): forward tangents, Sigma_theta part via T products, K_theta via a seeded VJP
    hx = torch.eye(d, device=x.device, dtype=x.dtype).expand(m_, d, d)     # d h_0/dx
    ht = torch.zeros(m_, d, d, device=x.device, dtype=x.dtype)             # (d h_0/dtheta) Sigma_theta,x
    T: List[Tensor] = []
    v: List[Tensor] = []
    c_all: List[Tensor] = []
    Kx = torch.zeros(m_, d, d, device=x.device, dtype=x.dtype)
    V = torch.zeros(m_, d, d, device=x.device, dtype=x.dtype)
    min_m = torch.full((m_,), float("inf"), device=x.device, dtype=x.dtype)
    for l in range(H):
        n_out, n_in = W[l].shape
        sW = s2[spec.w_slice[l]].reshape(n_out, n_in)
        sb = s2[spec.b_slice[l]] if spec.b_slice[l] is not None else torch.zeros(n_out, device=x.device, dtype=x.dtype)
        v.append(hbar[l] ** 2 @ sW.T + sb)                                   # (m, n_out)
        Uw = Sxtn[:, :, spec.w_slice[l]].reshape(m_, d, n_out, n_in)
        Ub = Sxtn[:, :, spec.b_slice[l]] if spec.b_slice[l] is not None else None
        tx = torch.einsum("kc,mcd->mkd", W[l], hx)
        tt = torch.einsum("kc,mcd->mkd", W[l], ht) + torch.einsum("mdkc,mc->mkd", Uw, hbar[l])
        if Ub is not None:
            tt = tt + Ub.transpose(1, 2)
        # T[q] = d a_l / d a_q for q <= l
        T = [torch.einsum("kc,mc,mcj->mkj", W[l], D[l - 1], Tq) for Tq in T]
        T.append(torch.eye(n_out, device=x.device, dtype=x.dtype).expand(m_, n_out, n_out))
        var_th = sum(torch.einsum("mkj,mj->mk", Tq * Tq, v[q]) for q, Tq in enumerate(T))
        var = torch.einsum("mkd,mde,mke->mk", tx, Sxn, tx) + var_th + 2.0 * (tx * tt).sum(-1)
        sd = var.clamp_min(1e-300).sqrt()
        mg = abar[l].abs() / sd
        min_m = torch.minimum(min_m, mg.min(dim=1).values)
        Phi_m = torch.special.ndtr(-mg)
        c = -(1.0 - a_) * torch.sign(abar[l]) * Phi_m
        Ee = (1.0 - a_) * sd * (_phi(mg) - mg * Phi_m)
        Ee2 = (1.0 - a_) ** 2 * var * ((1.0 + mg * mg) * Phi_m - mg * _phi(mg))
        Mx = tx @ Sxn + tt                                                  # G_l Sigma_Delta, x-columns
        Kx = Kx + (B[l] * c[:, None, :]) @ Mx
        V = V + (B[l] * (Ee2 - Ee * Ee).clamp_min(0)[:, None, :]) @ B[l].transpose(1, 2)
        c_all.append(c)
        hx = D[l][:, :, None] * tx
        ht = D[l][:, :, None] * tt
    Ktn = torch.zeros_like(Jtn)
    seed = torch.zeros(m_, d, W[H - 1].shape[0], device=x.device, dtype=x.dtype)
    Gx_seed = None
    for l in range(H - 1, -1, -1):
        seed = seed + B[l] * c_all[l][:, None, :]                           # total seed at a_l
        Ktn[:, :, spec.w_slice[l]] = torch.einsum("mdk,mc->mdkc", seed, hbar[l]).reshape(m_, d, -1)
        if spec.b_slice[l] is not None:
            Ktn[:, :, spec.b_slice[l]] = seed
        if l == 0:
            Gx_seed = seed @ W[0]
        else:
            seed = (seed @ W[l]) * D[l - 1][:, None, :]
    Ktn = Ktn * s2[None, None, :] + Gx_seed @ Sxtn

    # back to physical coordinates: y = s * y_n + mu, x_n = (x - mu) / s
    Jx = s[None, :, None] * Jxn / s[None, None, :]
    Jt = s[None, :, None] * Jtn
    Kx = s[None, :, None] * Kx * s[None, None, :]
    Kt = s[None, :, None] * Ktn
    V = s[None, :, None] * V * s[None, None, :]
    return dict(Jx=Jx, Jt=Jt, Kx=Kx, Kt=Kt, V=V, min_margin=min_m)


# ---------------------------------------------------------------------------
# Tracker used by linearized_rollout
# ---------------------------------------------------------------------------

class LinErrTracker:
    """
    Holds E (state block (M, d, d) and cross block (M, d, p)) for all particles.

        tracker = LinErrTracker(model, layout, M, d, p, dtype, device)
        pre = tracker.prepare(particles, Sigma_x, Sigma_xtheta, sigma_theta)   # BEFORE propagate_fn
        ...propagate_fn (updates Sigma_x in place)...
        eps = tracker.update(pre, Sigma_x_after)                               # (M,), also advances E
        tracker.reset(mask)                                                     # at resampling / resets
    """

    def __init__(self, model, layout, M: int, d: int, p: int, dtype, device, chunk: int = 128, measure: str = "coord"):
        if measure not in ("coord", "trace"):
            raise ValueError(f"measure must be 'coord' or 'trace', got {measure!r}")
        self.measure = measure
        self.eps_coord: Optional[Tensor] = None
        self.eps_trace: Optional[Tensor] = None
        self.spec = MLPSpec(model, layout, dtype, device)
        if self.spec.d != d or self.spec.p != p:
            raise ValueError(f"model has d={self.spec.d}, p={self.spec.p}; rollout has d={d}, p={p}")
        self.Exx = torch.zeros(M, d, d, device=device, dtype=dtype)
        self.Ext = torch.zeros(M, d, p, device=device, dtype=dtype)
        self.chunk = int(chunk)

    def prepare(self, particles: Tensor, Sigma_x: Optional[Tensor], Sigma_xtheta: Optional[Tensor],
                sigma_theta: Tensor) -> Dict[str, Tensor]:
        """
        Everything the update needs from the state at the START of the step (propagate_fn overwrites it).
        Advances the cross block E_x,theta IN PLACE (no second (M, d, p) buffer; nothing reads it between
        prepare and update), so call prepare exactly once per step, followed by update.
        """
        M, d = particles.shape
        p = self.spec.p
        if Sigma_xtheta is not None and not isinstance(Sigma_xtheta, Tensor):
            raise ValueError("linearization-error tracking needs a dense Sigma_xtheta (not the low-rank mode).")
        s2 = sigma_theta.to(particles.dtype) ** 2
        Exx_new = torch.empty_like(self.Exx)
        min_m = torch.empty(M, device=particles.device, dtype=particles.dtype)
        for i0 in range(0, M, self.chunk):
            sl = slice(i0, min(M, i0 + self.chunk))
            mc = sl.stop - sl.start
            Sx = Sigma_x[sl] if Sigma_x is not None else torch.zeros(mc, d, d, device=particles.device, dtype=particles.dtype)
            Sxt = Sigma_xtheta[sl] if Sigma_xtheta is not None else torch.zeros(mc, d, p, device=particles.device, dtype=particles.dtype)
            r = jacobians_and_defect(self.spec, particles[sl], Sx, Sxt, s2)
            Jx, Jt, Kx, Kt = r["Jx"], r["Jt"], r["Kx"], r["Kt"]
            Q = Jx @ Kx.transpose(1, 2) + Jt @ Kt.transpose(1, 2)
            Q = Q + Q.transpose(1, 2) + r["V"]
            Exx, Ext = self.Exx[sl], self.Ext[sl]
            cross = Jx @ Ext @ Jt.transpose(1, 2)
            En = Jx @ Exx @ Jx.transpose(1, 2) + cross + cross.transpose(1, 2) + Q
            Exx_new[sl] = 0.5 * (En + En.transpose(1, 2))
            self.Ext[sl] = Jx @ Ext + Kt                   # in place (cross above already used the old block)
            min_m[sl] = r["min_margin"]
        return dict(Exx=Exx_new, Ext=self.Ext, min_margin=min_m)

    def update(self, pre: Dict[str, Tensor], Sigma_x_after: Tensor) -> Tensor:
        """
        Advance E and return eps (M,) against the post-step state covariance, in the tracker's measure
        ("coord": relative_variance_error, "trace": trace_variance_error). Both are kept in eps_coord / eps_trace.
        """
        self.Exx, self.Ext = pre["Exx"], pre["Ext"]
        self.eps_coord = relative_variance_error(Sigma_x_after, self.Exx)
        self.eps_trace = trace_variance_error(Sigma_x_after, self.Exx)
        return self.eps_trace if self.measure == "trace" else self.eps_coord

    def reset(self, cov: bool = True, crosscov: bool = True) -> None:
        if cov:
            self.Exx.zero_()
        if crosscov:
            self.Ext.zero_()


def relative_variance_error(Sigma: Tensor, E: Tensor) -> Tensor:
    """eps = max_c |ln((Sigma + E)_cc / Sigma_cc)| per particle; inf if (Sigma + E)_cc <= 0; 0 where Sigma_cc = 0 and E_cc = 0."""
    sd = Sigma.diagonal(dim1=-2, dim2=-1)
    ed = E.diagonal(dim1=-2, dim2=-1)
    tot = sd + ed
    ratio = tot / sd.clamp_min(torch.finfo(sd.dtype).tiny)
    eps = ratio.clamp_min(torch.finfo(sd.dtype).tiny).log().abs()
    eps = torch.where((sd <= 0) & (ed == 0), torch.zeros_like(eps), eps)
    eps = torch.where(tot <= 0, torch.full_like(eps, float("inf")), eps)
    eps = torch.where((sd <= 0) & (ed == 0), torch.zeros_like(eps), eps)
    return eps.max(dim=-1).values


def trace_variance_error(Sigma: Tensor, E: Tensor) -> Tensor:
    """
    eps_tr = |ln( tr(Sigma + E) / tr Sigma )| per particle: the log error of the total variance. Independent of
    the dimension (one ratio, not a max over d coordinates) and weighted by variance (directions with almost
    no variance cannot dominate). inf if tr(Sigma + E) <= 0; 0 where tr Sigma = 0 and tr E = 0.
    """
    ts = Sigma.diagonal(dim1=-2, dim2=-1).sum(-1)
    te = E.diagonal(dim1=-2, dim2=-1).sum(-1)
    tot = ts + te
    tiny = torch.finfo(ts.dtype).tiny
    eps = (tot.clamp_min(tiny) / ts.clamp_min(tiny)).log().abs()
    eps = torch.where(tot <= 0, torch.full_like(eps, float("inf")), eps)
    return torch.where((ts <= 0) & (te == 0), torch.zeros_like(eps), eps)


# ---------------------------------------------------------------------------
# Linearization error vs tau along the nominal trajectory (single particle, no resampling)
# ---------------------------------------------------------------------------

def nominal_linerr_curves(model, layout, sigma_theta: Tensor, x0: Tensor, n_steps: int, taus, state_shape,
                          out_dim: int, jacobian_backend: str = "loop", seed: int = 0, verbose: bool = True,
                          P0=None, first_interval_only: bool = False):
    """
    Predicted linearization error eps_t (see relative_variance_error) for ONE particle on the nominal theta_bar
    trajectory from x0, when Sigma_x and Sigma_xtheta are reset to zero every tau steps WITHOUT resampling
    (linearized_rollout with M = 1, resample_every = 0, cov_reset_every = tau, linerr_track = True): the error a
    component accumulates between resets, at the points the nominal trajectory visits. Counterpart of
    uq_coherence.crosscov_deficit_curves for the linearization side.

    eps at step t is recorded after the step and before any reset at that step (as in linearized_rollout), so it
    is the error after (t - last reset) steps of accumulation; inf where the predicted variance went non-positive.
    Returns a DataFrame with columns tau, step, eps (coordinate measure), eps_trace (trace measure,
    trace_variance_error), wall_s (seconds for that tau's run).

    P0 (scalar variance, (d,) variances or (d, d)): start the FIRST interval's local covariance at the initial state
    covariance instead of a point mass (later intervals restart from a point mass as usual). The local Gaussian then
    covers the cloud of starting points, so eps in the first interval also reflects how far that cloud reaches into
    regions with different Jacobians (a heterogeneity check; the RMP itself never linearizes P0).
    first_interval_only: run only the first interval (min(tau, n_steps) steps); with P0 that is all that differs
    from the point-mass curve, whose later intervals are unchanged.
    """
    import time
    import numpy as np
    import pandas as pd
    from . import uq_propagation as uqp

    x0 = torch.as_tensor(x0, dtype=torch.float64).reshape(1, -1)
    d = x0.shape[1]
    S0 = None
    if P0 is not None:
        P = torch.as_tensor(P0, dtype=torch.float64)
        S0 = (P if P.ndim == 2 else torch.diag(P.expand(d).clone()) if P.ndim == 1
              else P * torch.eye(d, dtype=torch.float64)).reshape(1, d, d)
    frames = []
    for tau in [int(t) for t in taus]:
        t0 = time.perf_counter()
        n_run = min(tau, n_steps) if first_interval_only else n_steps
        st = uqp.linearized_rollout(
            model=model, x0_particles=x0, sigma_theta=sigma_theta, n_steps=n_run, n_local_samples=1, Sigma_x_init=S0,
            out_dim=out_dim, state_shape=state_shape, layout=layout,
            propagate_fn=uqp.propagate_full_gaussian, propagation_mode=uqp.PROPAGATION_MODE_FULL_GAUSSIAN,
            resample_every=0, cov_reset_every=tau, linerr_track=True, seed=seed,
            jacobian_backend=jacobian_backend, keep_resume_state=False, verbose=False)
        ex = st["extras"]
        eps = torch.stack(ex["linerr_eps_hist"]).double()[:, 0].numpy()                # (n_steps,), coordinate measure
        wall = time.perf_counter() - t0
        cols = dict(tau=tau, step=np.arange(1, len(eps) + 1), eps=eps, wall_s=wall)
        if ex.get("linerr_eps_trace_hist"):                                             # trace measure, logged alongside
            cols["eps_trace"] = torch.stack(ex["linerr_eps_trace_hist"]).double()[:, 0].numpy()
        frames.append(pd.DataFrame(cols))
        if verbose:
            print(f"  tau={tau}: {wall:.0f} s ({wall / n_run:.2f} s/step)", flush=True)
    return pd.concat(frames, ignore_index=True)
