# owner: Janice Adams
"""
Cross-covariance ("coherence") loss of the cropped reset in Algorithm 3, as a diagnostic.

Background
----------
Per particle, between resets, the first-order update is (Phi = J_x, B = J_theta at the particle's mean)

    S_x      <- Phi S_x Phi^T + Phi S_xtheta B^T + B S_thetax Phi^T + B Sigma_theta B^T
    S_xtheta <- Phi S_xtheta + B Sigma_theta

The middle two terms of the S_x update ("coherence") make the same theta keep pushing a particle the
same way. The cropped reset samples x and sets S_xtheta = 0, theta back to its prior: the particle
forgets which theta produced its displacement. Compared with the joint propagation (resample (x, theta)
jointly, M -> inf), the cross block that goes missing at a reset with pre-reset block S^- and the
state variance that goes missing because of it follow

    D_0 = S^-,                    D_{j+1} = Phi_j D_j
    L_0 = 0,                      L_{j+1} = Phi_j L_j Phi_j^T + Phi_j D_j B_j^T + B_j D_j^T Phi_j^T

(first order, relative to the joint propagation of the same mixture). The mixture-level deficit is the
average over particles, Lbar = (1/M) sum_i L_i (the means are unaffected in expectation).

What this module computes
-------------------------
1. Predicted loss of resetting NOW (every step, every particle; cheap): frozen Jacobians over a horizon
   h. With Phi, B held at this step's values, D_j B^T = Phi^j K, K = S^- B^T (d x d), so

       L_{j+1} = Phi L_j Phi^T + Phi^{j+1} K + (Phi^{j+1} K)^T,      only d x d products.

   Normalized by the mixture covariance at the same step (before any reset). L is generally INDEFINITE
   (the joint run can have less variance than the cropped one in some directions, e.g. when the
   dynamics rotate the accumulated displacement against the current parameter push), so it is split
   by the eigenvalues lam of the whitened deficit W L W, W = Sigma_mix^{-1/2}:

       q(h)    = sum(lam) / d  = tr(Sigma_mix^{-1} Lbar_h) / d       (net)
       qpos(h) = sum(max(lam, 0)) / d                               (variance the reset removes)
       qneg(h) = sum(min(lam, 0)) / d                               (variance the reset adds)
       qtr(h)  = tr(Lbar_h) / tr(Sigma_mix)
   and the same per particle (q_i, qpos_i). Frozen Jacobians are only accurate up to h ~ 10 steps
   (Lorenz-63, A): use h <= 10 for decisions.

2. Measured loss (optional, measure=True; one extra (M, d, p) block per open window):
   - cumulative: the joint run's cross block C_full (never zeroed, same update as S_xtheta) gives the
     total missing block D = C_full - S_xtheta; L_cum follows the recursion above with the TRUE
     Jacobians along the run, through every later reset. Reported as tr(Sigma_mix^{-1} Lbar_cum)/d,
     tr(Lbar_cum)/tr(Sigma_mix), and the implied signed spread -(1/d) logdet(I + Sigma_mix^{-1} Lbar_cum)
     (mean log generalized eigenvalue of cropped vs joint covariance; compare with the T1 signed spread).
     NaN when I + W Lbar_cum W is not positive definite (the linear transport has no saturation and can
     make the 'joint' covariance negative in some direction).
   - per particle, since its last reset (the counterpart of uq_linerr's eps): L_win^i follows the same
     recursion as L_cum (with the total missing block D^i, i.e. all chops so far) but restarts at 0 at every
     reset, so it is the error of the particle's current local covariance Sigma^i caused by the chopping:
         r^i_c = (Sigma^i + L_win^i)_cc / Sigma^i_cc     (> 1: Sigma^i too narrow, < 1: too wide)
         eps^i = max_c |ln r^i_c|   (inf if some (Sigma^i + L_win^i)_cc <= 0),   slog^i = mean_c ln r^i_c
     Same definition and convention as uq_linerr.relative_variance_error with E -> L_win. Reported per
     particle via after_step's diag (coh_eps_*) and the tracker's eps_last / slog_last.
   - per reset: for each resampling event a window carries that reset's own D, L forward with the true
     Jacobians for max(horizons) steps and records q at the same horizons, normalized by Sigma_mix at
     the reset step, next to the frozen prediction made at that step. At most window_max windows are
     open at once (small tau would otherwise open one per reset); resets beyond that are skipped.

Timing: the frozen prediction at step t uses the Jacobians of step t (evaluated at the means at the
start of the step) and the cross block after step t, i.e. the block a reset at the end of step t would
throw away.

Scope: dense Sigma_xtheta (propagate_full_gaussian). Jacobians: analytic and batched for the Leaky-ReLU
MLPs handled by uq_linerr.MLPSpec; any other model falls back to uq_jacobians (one particle at a time).
Diagnostic only: never changes the rollout. Not carried across a resumed rollout (restarts from zero).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from .param_utils import ParamLayout


# ---------------------------------------------------------------------------
# Jacobians
# ---------------------------------------------------------------------------

def mlp_jacobians(spec, x: Tensor) -> Tuple[Tensor, Tensor]:
    """Physical-coordinate J_x (m, d, d) and J_theta (m, d, p) at points x (m, d), theta_bar.
    Same computation as the Jacobian part of uq_linerr.jacobians_and_defect."""
    W, b, H, a_ = spec.W, spec.b, spec.H, spec.alpha
    m_, d = x.shape
    s = spec.s_in
    xn = (x - spec.mu_in) / s
    hbar, D = [xn], []
    h = xn
    for l in range(H):
        a = h @ W[l].T + b[l]
        Dl = torch.where(a > 0, torch.ones_like(a), torch.full_like(a, a_))
        D.append(Dl)
        h = Dl * a
        hbar.append(h)
    A: List[Optional[Tensor]] = [None] * (H + 1)
    A[H] = torch.eye(d, device=x.device, dtype=x.dtype).expand(m_, d, d)
    for l in range(H - 1, -1, -1):
        A[l] = (A[l + 1] @ W[l + 1]) * D[l][:, None, :]
    Jxn = A[0] @ W[0]
    Jtn = torch.zeros(m_, d, spec.p, device=x.device, dtype=x.dtype)
    for l in range(H + 1):
        Jtn[:, :, spec.w_slice[l]] = torch.einsum("mok,mc->mokc", A[l], hbar[l]).reshape(m_, d, -1)
        if spec.b_slice[l] is not None:
            Jtn[:, :, spec.b_slice[l]] = A[l]
    Jx = s[None, :, None] * Jxn / s[None, None, :]
    Jt = s[None, :, None] * Jtn
    return Jx, Jt


def generic_jacobians(model, layout, state_shape, out_dim, x: Tensor, backend: str = "loop") -> Tuple[Tensor, Tensor]:
    """J_x (m, d, d), J_theta (m, d, p) via uq_jacobians, one particle at a time (any model)."""
    from .uq_jacobians import _JACOBIAN_BACKENDS
    fn = _JACOBIAN_BACKENDS[backend]
    Jx, Jt = [], []
    for i in range(x.shape[0]):
        _, jx, jt = fn(model=model, mu_x=x[i], state_shape=state_shape, layout=layout, out_dim=out_dim)
        Jx.append(jx.to(x.dtype))
        Jt.append(jt.to(x.dtype))
    return torch.stack(Jx), torch.stack(Jt)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _sym(A: Tensor) -> Tensor:
    return 0.5 * (A + A.transpose(-1, -2))


def frozen_deficit(Phi: Tensor, K: Tensor, horizons: Sequence[int]) -> Dict[int, Tensor]:
    """
    L_h for frozen Phi (m, d, d) and K = S^- B^T (m, d, d):
        L_0 = 0,  L_{j+1} = Phi L_j Phi^T + Phi^{j+1} K + (Phi^{j+1} K)^T.
    Returns {h: (m, d, d)} for every h in horizons.
    Check: Phi = I, K = c I  ->  L_h = 2 h c I.
    """
    hs = sorted(set(int(h) for h in horizons))
    out: Dict[int, Tensor] = {}
    L = torch.zeros_like(K)
    P = Phi.clone()                                   # Phi^{j+1}
    for j in range(hs[-1]):
        src = P @ K
        L = Phi @ L @ Phi.transpose(-1, -2) + src + src.transpose(-1, -2)
        P = Phi @ P
        if j + 1 in hs:
            out[j + 1] = L.clone()
    return out


def mixture_cov(mus: Tensor, Sigma_x: Optional[Tensor]) -> Tensor:
    """Total covariance of (1/M) sum_i N(mus_i, Sigma_x_i) (1/M normalization)."""
    mc = mus - mus.mean(dim=0, keepdim=True)
    C = mc.T @ mc / mus.shape[0]
    if Sigma_x is not None:
        C = C + Sigma_x.mean(dim=0)
    return _sym(C)


def whitened_trace(Sigma_mix: Tensor, L: Tensor) -> Tensor:
    """tr(Sigma_mix^{-1} L) / d for L (..., d, d)."""
    d = Sigma_mix.shape[-1]
    Lf = L.reshape(-1, d, d)
    X = torch.linalg.solve(Sigma_mix.expand(Lf.shape[0], d, d), Lf)
    return (X.diagonal(dim1=-2, dim2=-1).sum(-1) / d).reshape(L.shape[:-2])


def inv_sqrt(Sigma: Tensor) -> Tensor:
    """Symmetric Sigma^{-1/2} (Sigma symmetric positive definite)."""
    lam, V = torch.linalg.eigh(_sym(Sigma))
    lam = lam.clamp_min(lam.max() * 1e-14)
    return (V * lam.rsqrt()[None, :]) @ V.T


def whitened_eigs(W: Tensor, L: Tensor) -> Tensor:
    """Eigenvalues (..., d) of W L W (W = Sigma_mix^{-1/2})."""
    return torch.linalg.eigvalsh(_sym(W @ L @ W))


def mixture_log_ratios(W: Tensor, Lbar: Tensor) -> Tuple[Tensor, bool]:
    """
    Log variance ratios of the corrected vs the algorithm's mixture covariance along the whitened
    directions: ln eig(I + W Lbar W), W = Sigma_mix^{-1/2}, Lbar = a (d, d) covariance correction
    (the cross-covariance deficit, or the mean predicted linearization error).
    Convention as linerr's r: > 0 = the algorithm's mixture is too narrow there, < 0 = too wide.
    Returns (log ratios (d,), ok); ok = False (and NaN entries) where I + W Lbar W is not positive definite.
    """
    one = 1.0 + torch.linalg.eigvalsh(_sym(W @ Lbar @ W))
    ok = bool((one > 0).all())
    return torch.where(one > 0, one.clamp_min(1e-300).log(), torch.full_like(one, float("nan"))), ok


def split_q(ev: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """(net, positive part, negative part), each sum / d over the last axis."""
    d = ev.shape[-1]
    return ev.sum(-1) / d, ev.clamp_min(0).sum(-1) / d, ev.clamp_max(0).sum(-1) / d


# ---------------------------------------------------------------------------
# Tracker used by linearized_rollout
# ---------------------------------------------------------------------------

class CoherenceTracker:
    """
        tracker = CoherenceTracker(model, layout, M, d, p, dtype, device, horizons=(5, 10, 20))
        pre  = tracker.prepare(particles, Sigma_xtheta, sigma_theta)        # BEFORE propagate_fn
        ...propagate_fn (updates Sigma_x, Sigma_xtheta in place)...
        diag, q_i = tracker.after_step(pre, mus, Sigma_x, Sigma_xtheta)     # after the step, before any reset
        tracker.on_reset(step)                                              # at a resampling event, BEFORE zeroing
    """

    def __init__(self, model, layout: ParamLayout, M: int, d: int, p: int, dtype, device,
                 horizons: Sequence[int] = (5, 10, 20), measure: bool = False, window_max: int = 8,
                 chunk: int = 128, state_shape=None, out_dim=None, jacobian_backend: str = "loop"):
        self.M, self.d, self.p = M, d, p
        self.horizons = sorted(set(int(h) for h in horizons))
        if not self.horizons or self.horizons[0] < 1:
            raise ValueError("horizons must be positive integers.")
        self.measure = bool(measure)
        self.window_max = int(window_max)
        self.chunk = int(chunk)
        self.spec = None
        try:
            from .uq_linerr import MLPSpec
            self.spec = MLPSpec(model, layout, dtype, device)
            if self.spec.d != d or self.spec.p != p:
                raise ValueError(f"model has d={self.spec.d}, p={self.spec.p}; rollout has d={d}, p={p}")
        except ValueError as e:
            if "rollout has" in str(e):
                raise
            self.spec = None                     # not a supported MLP: generic Jacobians
        self._generic = (model, layout, state_shape, out_dim, jacobian_backend)
        if self.measure:
            self.C_full = torch.zeros(M, d, p, device=device, dtype=dtype)
            self.L_cum = torch.zeros(M, d, d, device=device, dtype=dtype)
            self.L_win = torch.zeros(M, d, d, device=device, dtype=dtype)
            self.windows: List[dict] = []
            self.records: List[dict] = []
            self.n_skipped = 0
        self._last = None                         # (Jx, Jt, Sigma_mix, q_pred) of the latest step
        self.eps_last = None                      # per-particle eps / slog of the latest step (measure mode)
        self.slog_last = None

    # -- Jacobians at the start of the step --
    def _jacobians(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        if self.spec is None:
            model, layout, state_shape, out_dim, backend = self._generic
            return generic_jacobians(model, layout, state_shape, out_dim, x, backend)
        Jx = torch.empty(x.shape[0], self.d, self.d, device=x.device, dtype=x.dtype)
        Jt = torch.empty(x.shape[0], self.d, self.p, device=x.device, dtype=x.dtype)
        for i0 in range(0, x.shape[0], self.chunk):
            sl = slice(i0, min(x.shape[0], i0 + self.chunk))
            Jx[sl], Jt[sl] = mlp_jacobians(self.spec, x[sl])
        return Jx, Jt

    @torch.no_grad()
    def prepare(self, particles: Tensor, Sigma_xtheta: Optional[Tensor], sigma_theta: Tensor) -> Dict[str, Tensor]:
        if Sigma_xtheta is not None and not isinstance(Sigma_xtheta, Tensor):
            raise ValueError("coherence tracking needs a dense Sigma_xtheta (not the low-rank mode).")
        Jx, Jt = self._jacobians(particles)
        JtT = Jt.transpose(-1, -2)
        if self.measure:
            s2 = sigma_theta.to(Jt.dtype) ** 2
            # cumulative deficit: missing block before this step, then advance everything with this step's Jacobians
            D = self.C_full - Sigma_xtheta if Sigma_xtheta is not None else self.C_full
            src = Jx @ D @ JtT
            self.L_cum = _sym(Jx @ self.L_cum @ Jx.transpose(-1, -2) + src + src.transpose(-1, -2))
            self.L_win = _sym(Jx @ self.L_win @ Jx.transpose(-1, -2) + src + src.transpose(-1, -2))
            self.C_full = Jx @ self.C_full + Jt * s2
            for w in self.windows:
                src = Jx @ w["D"] @ JtT
                w["L"] = _sym(Jx @ w["L"] @ Jx.transpose(-1, -2) + src + src.transpose(-1, -2))
                w["D"] = Jx @ w["D"]
                w["age"] += 1
                if w["age"] in self.horizons:
                    q, qp, qn = split_q(whitened_eigs(w["W"], w["L"].mean(0)))
                    qi = whitened_trace(w["Smix"], w["L"])
                    w["rec"][w["age"]] = dict(q=float(q), qpos=float(qp), qneg=float(qn), qi_med=float(qi.median()),
                                              qtr=float(w["L"].mean(0).diagonal().sum() / w["Smix"].diagonal().sum()))
            done = [w for w in self.windows if w["age"] >= self.horizons[-1]]
            for w in done:
                self.records.append(dict(step=w["step"], pred=w["pred"], real=w["rec"]))
            self.windows = [w for w in self.windows if w["age"] < self.horizons[-1]]
        return dict(Jx=Jx, Jt=Jt)

    @torch.no_grad()
    def after_step(self, pre: Dict[str, Tensor], mus: Tensor, Sigma_x: Optional[Tensor],
                   Sigma_xtheta: Optional[Tensor]) -> Tuple[Dict[str, float], Tensor]:
        """Predicted loss of a reset at the end of this step.
        Returns (diag dict, per-particle (M, n_horizons, 2) tensor of [q_i, qpos_i])."""
        Jx, Jt = pre["Jx"], pre["Jt"]
        Smix = mixture_cov(mus, Sigma_x)
        W = inv_sqrt(Smix)
        trS = Smix.diagonal().sum()
        if Sigma_xtheta is None:
            K = torch.zeros_like(Jx)
        else:
            K = Sigma_xtheta @ Jt.transpose(-1, -2)                               # (M, d, d)
        Ls = frozen_deficit(Jx, K, self.horizons)
        diag: Dict[str, float] = {}
        per = []
        pred = {}
        for h in self.horizons:
            q, qp, qn = split_q(whitened_eigs(W, Ls[h].mean(0)))
            qi, qpi, _ = split_q(whitened_eigs(W, Ls[h]))                         # (M,)
            per.append(torch.stack([qi, qpi], dim=-1))
            qtr = float(Ls[h].mean(0).diagonal().sum() / trS)
            diag[f"coh_q_h{h}"] = float(q)
            diag[f"coh_qpos_h{h}"] = float(qp)
            diag[f"coh_qneg_h{h}"] = float(qn)
            diag[f"coh_qtr_h{h}"] = qtr
            diag[f"coh_qi_med_h{h}"] = float(qi.median())
            diag[f"coh_qi_q90_h{h}"] = float(torch.quantile(qi, 0.9))
            diag[f"coh_qposi_med_h{h}"] = float(qpi.median())
            diag[f"coh_qposi_q90_h{h}"] = float(torch.quantile(qpi, 0.9))
            pred[h] = dict(q=float(q), qpos=float(qp), qneg=float(qn), qi_med=float(qi.median()), qtr=qtr)
        if self.measure:
            Lc = self.L_cum.mean(0)
            ev = whitened_eigs(W, Lc)
            q, qp, qn = split_q(ev)
            diag["coh_cum_q"], diag["coh_cum_qpos"], diag["coh_cum_qneg"] = float(q), float(qp), float(qn)
            diag["coh_cum_qtr"] = float(Lc.diagonal().sum() / trS)
            one = 1.0 + ev
            diag["coh_cum_slog"] = float(-torch.log(one).mean()) if bool((one > 0).all()) else float("nan")
            diag["coh_windows_open"] = len(self.windows)
            if Sigma_x is not None:
                from .uq_linerr import relative_variance_error
                eps = relative_variance_error(Sigma_x, self.L_win)                         # (M,)
                sd = Sigma_x.diagonal(dim1=-2, dim2=-1)
                tot = sd + self.L_win.diagonal(dim1=-2, dim2=-1)
                ok = (sd > 0).all(-1) & (tot > 0).all(-1)
                slog = torch.where(ok, (tot.clamp_min(1e-300) / sd.clamp_min(1e-300)).log().mean(-1),
                                   torch.full_like(eps, float("nan")))
                self.eps_last, self.slog_last = eps, slog
                fin = eps[torch.isfinite(eps)]
                diag["coh_eps_median"] = float(eps.median())
                diag["coh_eps_q90"] = float(torch.quantile(eps.nan_to_num(posinf=1e300), 0.9))
                diag["coh_eps_inf_frac"] = float((~torch.isfinite(eps)).float().mean())
                diag["coh_slog_median"] = float(slog.nanmedian()) if bool(ok.any()) else float("nan")
        self._last = dict(Smix=Smix, W=W, pred=pred)
        return diag, torch.stack(per, dim=1)

    @torch.no_grad()
    def on_reset(self, Sigma_xtheta: Optional[Tensor], step: int, parent_idx: Optional[Tensor] = None) -> None:
        """Call at a resampling event, after after_step and BEFORE Sigma_xtheta is zeroed.
        parent_idx (M,): component each new particle was drawn from. The resampler shuffles the particles
        (and with L > 1 may duplicate or drop components), so the per-particle deficit state must follow
        the lineage: new particle k inherits the D / L of component parent_idx[k]."""
        if not self.measure:
            return
        if parent_idx is not None:
            parent_idx = parent_idx.to(self.C_full.device)
            self.C_full = self.C_full[parent_idx]
            self.L_cum = self.L_cum[parent_idx]
            for w in self.windows:
                w["D"], w["L"] = w["D"][parent_idx], w["L"][parent_idx]
            if Sigma_xtheta is not None:
                Sigma_xtheta = Sigma_xtheta[parent_idx]
        self.L_win.zero_()                    # the local covariance restarts from a point mass
        if Sigma_xtheta is None or self._last is None or self.window_max <= 0:
            return
        if len(self.windows) >= self.window_max:
            self.n_skipped += 1
            return
        self.windows.append(dict(step=int(step), D=Sigma_xtheta.clone(), L=torch.zeros_like(self.L_cum),
                                 age=0, Smix=self._last["Smix"].clone(), W=self._last["W"].clone(),
                                 pred=self._last["pred"], rec={}))

    def summary(self) -> dict:
        out = dict(horizons=list(self.horizons))
        if self.measure:
            out.update(records=list(self.records), n_skipped=self.n_skipped,
                       open_windows=[dict(step=w["step"], pred=w["pred"], real=w["rec"]) for w in self.windows])
        return out


# ---------------------------------------------------------------------------
# Cross-covariance error vs tau along the nominal trajectory (single particle, any model)
# ---------------------------------------------------------------------------

def _subspace_log_ratios(S: np.ndarray, F: np.ndarray, keep: np.ndarray, U: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """ln r_k for F v = r S v restricted to the eigen-directions of S selected by `keep` (S = U diag(lam) U^T)."""
    Uk, lk = U[:, keep], lam[keep]
    w = 1.0 / np.sqrt(lk)
    G = (Uk.T @ F @ Uk) * w[:, None] * w[None, :]
    r = np.linalg.eigvalsh(0.5 * (G + G.T))
    return np.log(np.clip(r, 1e-300, None))


def crosscov_deficit_curves(model, layout, sigma_theta: Tensor, x0: Tensor, n_steps: int, taus: Sequence[int],
                            state_shape, out_dim: int, jacobian_backend: str = "vmap", var_frac: float = 0.99,
                            rel_cut: float = 1e-12, check: bool = True, progress_every: int = 0, P0=None):
    """
    Error from zeroing the state-parameter cross-covariance every tau steps, for ONE particle on the nominal
    theta_bar trajectory from x0, with no resampling. Any model with a uq_jacobians backend; Jacobians are
    computed once per step and used for every tau in the same pass (not stored).

    Per step, with J_x, J_theta at the nominal point and Sigma_theta = diag(sigma_theta^2), for each tau:
        L <- J_x L J_x^T + J_x D J_theta^T + J_theta D^T J_x^T          (state-cov deficit, uses old D)
        D <- J_x D                                                     (cross-cov deficit)
        S <- J_x S J_x^T + J_x C J_theta^T + J_theta C^T J_x^T + J_theta Sigma_theta J_theta^T
        C <- J_x C + J_theta Sigma_theta                               (S, C: the chopped run)
        if (t + 1) % tau == 0:  D <- D + C;  C <- 0
    from S = C = D = L = 0; S + L is the never-zeroed covariance (checked against a no-chop run if `check`).
    P0 (scalar variance, (d,) variances or (d, d)): start S (and the check run) at the initial state covariance instead of
    0. D and L are unchanged; the ratios become relative to the total variance V + S (V = propagated P0) instead of the
    parameter-driven part only (the state-driven-spread correction).

    Error measures per step (r: generalized eigenvalues of (S + L, S); s > 0: chopped too narrow):
        s        mean ln r over the directions of S with eigenvalue > rel_cut * max (all of them in practice)
        eps      max |ln r| over the same directions
        s_top    mean ln r over the leading eigen-directions of S holding var_frac of tr S  (k_top of them)
        s_trace  ln( tr(S + L) / tr S )
        eps_coord  max_c |ln( (S + L)_cc / S_cc )|   (same form as the linearization error's coordinate measure;
                   unlike eps it has no near-zero denominator from the thin direction of S)
        eps_coord_clip0  max(0, max_c ln( (S + L)_cc / S_cc )): worst-coordinate narrowing only (s can be < 0 where
                   the resets add predicted variance, e.g. rotating dynamics; only the narrowing is guaranteed)
        lnr_coord_min    min_c ln( (S + L)_cc / S_cc )  (most negative coordinate, for the sign check)
        tr_F, tr_S       tr(S + L) (the never-zeroed linear covariance, V + S + L) and tr S (the chopped one)
    Returns (curves, checks) as pandas DataFrames: curves has tau, step, s, eps, s_top, k_top, k_all,
    s_trace, eps_coord, eps_coord_clip0, lnr_coord_min, tr_F, tr_S; checks has tau, max_rel_diff = max_t ||S + L - S_F||_F / ||S_F||_F (NaN if check=False).
    """
    import time
    import pandas as pd
    from .uq_jacobians import _JACOBIAN_BACKENDS

    fn = _JACOBIAN_BACKENDS[jacobian_backend]
    dtype = torch.float64
    x = torch.as_tensor(x0, dtype=dtype).reshape(-1).clone()
    sig = sigma_theta.to(dtype)
    var = sig.square()
    d, p = x.numel(), sig.numel()
    taus = [int(t) for t in taus]
    z = lambda *shape: torch.zeros(*shape, dtype=dtype)
    if P0 is None:
        S0 = z(d, d)
    else:
        P = torch.as_tensor(P0, dtype=dtype)
        S0 = P.clone() if P.ndim == 2 else torch.diag(P.expand(d).clone()) if P.ndim == 1 else P * torch.eye(d, dtype=dtype)
    st = {tau: dict(S=S0.clone(), C=z(d, p), D=z(d, p), L=z(d, d)) for tau in taus}
    if check:
        SF, CF = S0.clone(), z(d, p)
        max_rel = {tau: 0.0 for tau in taus}
    rows = []
    t0 = time.perf_counter()
    for t in range(n_steps):
        mu_y, Jx, Jt = fn(model=model, mu_x=x, state_shape=state_shape, layout=layout, out_dim=out_dim)
        Jx, Jt = Jx.detach().to(dtype), Jt.detach().to(dtype)
        JtS = Jt * var.unsqueeze(0)                                    # J_theta Sigma_theta  (d, p)
        Q = JtS @ Jt.T                                                 # J_theta Sigma_theta J_theta^T
        Q = 0.5 * (Q + Q.T)
        for tau in taus:
            v = st[tau]
            ADB = Jx @ (v["D"] @ Jt.T)
            v["L"] = _sym(Jx @ v["L"] @ Jx.T + ADB + ADB.T)
            v["D"] = Jx @ v["D"]
            ACB = Jx @ (v["C"] @ Jt.T)
            v["S"] = _sym(Jx @ v["S"] @ Jx.T + ACB + ACB.T + Q)
            v["C"] = Jx @ v["C"] + JtS
            if (t + 1) % tau == 0:
                v["D"] = v["D"] + v["C"]
                v["C"] = z(d, p)
        if check:
            ACB = Jx @ (CF @ Jt.T)
            SF = _sym(Jx @ SF @ Jx.T + ACB + ACB.T + Q)
            CF = Jx @ CF + JtS
            SFn = SF.numpy()
            nF = np.linalg.norm(SFn)
        x = mu_y.to(dtype).reshape(-1).detach()
        del Jx, Jt, JtS, Q
        for tau in taus:
            S, L = st[tau]["S"].numpy(), st[tau]["L"].numpy()
            F = S + L
            lam, U = np.linalg.eigh(S)
            keep_all = lam > rel_cut * lam.max()
            lnr = _subspace_log_ratios(S, F, keep_all, U, lam)
            order = np.argsort(lam)[::-1]
            cum = np.cumsum(lam[order]) / lam[keep_all].sum()
            k_top = int(np.searchsorted(cum, var_frac) + 1)
            keep_top = np.zeros(d, dtype=bool); keep_top[order[:k_top]] = True
            lnr_top = _subspace_log_ratios(S, F, keep_top & keep_all, U, lam)
            rows.append(dict(tau=tau, step=t + 1, s=float(lnr.mean()), eps=float(np.abs(lnr).max()),
                             s_top=float(lnr_top.mean()), k_top=k_top, k_all=int(keep_all.sum()),
                             s_trace=float(np.log(np.trace(F) / np.trace(S))),
                             eps_coord=float(np.abs(lnc := np.log(np.clip(np.diag(F), 1e-300, None)
                                                                   / np.clip(np.diag(S), 1e-300, None))).max()),
                             eps_coord_clip0=float(max(lnc.max(), 0.0)), lnr_coord_min=float(lnc.min()),
                             tr_F=float(np.trace(F)), tr_S=float(np.trace(S))))
            if check and nF > 0:
                max_rel[tau] = max(max_rel[tau], float(np.linalg.norm(F - SFn) / nF))
        if progress_every and (t + 1) % progress_every == 0:
            el = time.perf_counter() - t0
            print(f"  step {t + 1}/{n_steps}: {el:.0f} s elapsed, {el / (t + 1):.2f} s/step", flush=True)
    curves = pd.DataFrame(rows)
    checks = pd.DataFrame([dict(tau=tau, max_rel_diff=(max_rel[tau] if check else float("nan"))) for tau in taus])
    return curves, checks
