# owner: Janice Adams
"""
Algorithm 3 (Resampled Moment Propagation) with a LOW-RANK state-parameter
cross-covariance -- step-truncation applied to Sigma_xtheta.

Why
---
propagate_full_gaussian stores, per particle, the dense cross-covariance
Sigma_xtheta in R^{d x p}. For the Kolmogorov FNO (d = 4096, p = 124,561,
float32) that is 2.04 GB per particle, which caps the particle count S.

Usage
-----
    from uqcore import uq_lowrank as uqlr
    state = uqp.linearized_rollout(
        ...,
        propagate_fn=uqlr.make_propagate_lowrank(rank=512),
        propagation_mode=uqp.PROPAGATION_MODE_LOWRANK,
    )

Everything else about linearized_rollout (resampling, histories, saving,
resuming, finalize_rollout_state) works unchanged; the rollout's
Sigma_xtheta slot just holds a (U, W) tuple instead of a dense tensor.

Method
------
Each particle's cross-covariance is stored as two thin factors,

    Sigma_xtheta ~= U W^T,    U: (d, r),  W: (p, r),

and the dense (d, p) cross-covariance is NEVER formed. Per particle, per step:

  1. Jacobians J_x (d, d) and J_theta (d, p) at the particle's mean, from the
     same backends uq_jacobians.py uses (J_theta is a per-particle temporary,
     exactly as in propagate_full_gaussian; it is not stored).
  2. Thin product P = J_x U (d, r).
  3. State covariance (paper Eq. 53), cross term from the factors:
         Sigma_y = J_x Sigma_x J_x^T + J_theta Sigma_theta J_theta^T
                   + P (J_theta W)^T + (J_theta W) P^T
  4. New cross-covariance (paper Eq. 54), implicit:
         N = J_x Sigma_xtheta + J_theta Sigma_theta = P W^T + J_theta Sigma_theta
  5. Round N to rank r with a two-pass randomized SVD (Halko, Martinsson &
     Tropp 2011) that touches N only through products with thin matrices,
         N X   = P (W^T X) + J_theta (Sigma_theta X)        X: (p, ell)
         N^T Y = W (P^T Y) + Sigma_theta (J_theta^T Y)      Y: (d, ell)
     with ell = r + oversample samples and n_power_iter power iterations,
     then a small (ell, ell) eigendecomposition. Result: new U (orthonormal,
     d x r) and W = N^T U (p x r), i.e. U W^T = U U^T N.
  6. At a resampling event linearized_rollout resets U, W to zero (rank 0).

Memory per particle: Sigma_x (d^2) + U, W ((d + p) r). For Kolmogorov at
r = 512: 67 MB + 0.26 GB, instead of 67 MB + 2.04 GB.

What the Kolmogorov tests showed (FNO_Kolmogorov_lowrank_test.ipynb)
-------------------------------------------------------------------------
- The fresh per-step term J_theta Sigma_theta is high-rank (~435 directions
  for 99% of its energy, ~911 for 99.9%), so rounding error is largest on
  the first step after each resample (~0.2 at r = 256, ~0.1 at r = 512) and
  falls through the window as the accumulated, low-rank part dominates.
- Effect on Sigma_x is small: std error vs dense <= 1.8e-4 (r = 256) and
  <= 3e-5 (r = 512) within a window; indistinguishable from dense vs MC.
- Time per step about the same as dense (Jacobians dominate).

Diagnostics: each step's diag_hist entry gets trunc_err_max / trunc_err_mean,
the relative Frobenius rounding error ||N - U W^T|| / ||N|| over particles.
It is computed from the small Gram matrix and an O(d p) norm, so in float32
it has a noise floor of roughly 1e-4.

Reproducibility: the randomized SVD uses its own generator (svd_seed), so it
doesn't shift the rollout's random stream. That generator's state is not
saved with the rollout, so a resumed run uses fresh SVD randomness -- a
negligible effect on results, but bitwise reproducibility across a resume is
not guaranteed.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

from .param_utils import ParamLayout
from .uq_jacobians import _JACOBIAN_BACKENDS
from . import uq_propagation as uqp

PROPAGATION_MODE_LOWRANK = uqp.PROPAGATION_MODE_LOWRANK


# ---------------------------------------------------------------------------
# Core math for one particle (pure function of matrices -- unit-testable)
# ---------------------------------------------------------------------------

def lowrank_moment_step(
    J_x: Tensor,             # (d, d)
    J_theta: Tensor,         # (d, p)
    Sigma_x: Tensor,         # (d, d)
    U: Tensor,               # (d, r)   Sigma_xtheta ~= U W^T
    W: Tensor,               # (p, r)
    sigma_theta: Tensor,     # (p,)
    rank: int,
    oversample: int = 10,
    n_power_iter: int = 1,
    generator: Optional[torch.Generator] = None,
    norm_chunk_rows: int = 256,
) -> Tuple[Tensor, Tensor, Tensor, float]:
    """
    One full-Gaussian moment step with a factored cross-covariance.

    Returns (Sigma_y, U_new, W_new, trunc_rel_err), with U_new: (d, r_eff),
    W_new: (p, r_eff), r_eff = min(rank, ell), ell = min(rank + oversample, d, p).
    """
    d, p = J_theta.shape
    device, dtype = J_theta.device, J_theta.dtype
    var = sigma_theta.square()

    # ---- state covariance (Eq. 53), never forming the (d, p) cross-cov ----
    P = J_x @ U                                   # (d, r)
    Sigma_x_term = J_x @ Sigma_x @ J_x.T          # (d, d)

    J_theta_weighted = J_theta * sigma_theta.unsqueeze(0)
    Sigma_theta_term = J_theta_weighted @ J_theta_weighted.T
    del J_theta_weighted

    cross_term = P @ (J_theta @ W).T              # (d, d) == J_x Sigma_xtheta J_theta^T
    Sigma_y = Sigma_x_term + Sigma_theta_term + cross_term + cross_term.T
    Sigma_y = 0.5 * (Sigma_y + Sigma_y.T)
    del Sigma_x_term, Sigma_theta_term, cross_term

    # ---- cross-covariance (Eq. 54) + rounding, matrix-free in N ----
    def N_mul(X: Tensor) -> Tensor:               # (p, ell) -> (d, ell)
        return P @ (W.T @ X) + J_theta @ (var.unsqueeze(1) * X)

    def Nt_mul(Y: Tensor) -> Tensor:              # (d, ell) -> (p, ell)
        return W @ (P.T @ Y) + var.unsqueeze(1) * (J_theta.T @ Y)

    # Stage A: range finder with power iteration (QR after every product).
    ell = min(rank + oversample, d, p)
    Omega = torch.randn(p, ell, device=device, dtype=dtype, generator=generator)
    Q, _ = torch.linalg.qr(N_mul(Omega))          # (d, ell), orthonormal
    for _ in range(n_power_iter):
        Q_tilde, _ = torch.linalg.qr(Nt_mul(Q))   # (p, ell)
        Q, _ = torch.linalg.qr(N_mul(Q_tilde))    # (d, ell)

    # Stage B: project, small eigendecomposition, keep top r.
    Z = Nt_mul(Q)                                  # (p, ell) = N^T Q = B^T
    G = Z.T.double() @ Z.double()                  # (ell, ell) = Q^T N N^T Q
    evals, evecs = torch.linalg.eigh(G)            # ascending
    r_eff = min(rank, ell)
    E = evecs[:, -r_eff:].flip(1).to(dtype)        # top r_eff, largest first
    U_new = Q @ E                                  # (d, r_eff), orthonormal
    W_new = Z @ E                                  # (p, r_eff) = N^T U_new

    # ---- rounding diagnostic: ||N - U_new W_new^T||_F / ||N||_F ----
    nPW2 = ((P.T.double() @ P.double()) * (W.T.double() @ W.double())).sum()
    cross2 = (P.double() * (J_theta @ (var.unsqueeze(1) * W)).double()).sum()
    nJD2 = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(0, d, norm_chunk_rows):
        nJD2 += (J_theta[i:i + norm_chunk_rows] * var.unsqueeze(0)).double().square().sum()
    normN2 = (nPW2 + 2.0 * cross2 + nJD2).item()
    kept2 = evals[-r_eff:].sum().item()
    trunc_rel_err = math.sqrt(max(normN2 - kept2, 0.0) / normN2) if normN2 > 0 else 0.0

    return Sigma_y, U_new, W_new, trunc_rel_err


# ---------------------------------------------------------------------------
# One step for all particles
# ---------------------------------------------------------------------------

def propagate_lowrank(
    model: torch.nn.Module,
    particles: Tensor,                 # (M, d)
    Sigma_x: Optional[Tensor],         # (M, d, d), updated in place
    U: Optional[Tensor],               # (M, d, r), updated in place
    W: Optional[Tensor],               # (M, p, r), updated in place
    sigma_theta: Tensor,               # (p,)
    out_dim: int,
    state_shape: Tuple[int, ...],
    rank: int,
    layout: Optional[ParamLayout] = None,
    oversample: int = 10,
    n_power_iter: int = 1,
    generator: Optional[torch.Generator] = None,
    jacobian_backend: str = "vmap",
) -> Tuple[Tensor, Tensor, Tensor, Tensor, list]:
    """
    Low-rank counterpart of uq_propagation.propagate_full_gaussian.

    Returns (mus, Sigma_x, U, W, trunc_errs). Like the patched
    propagate_full_gaussian, Sigma_x, U and W are updated IN PLACE; pass
    clones if you need to keep the inputs.
    """
    if jacobian_backend not in _JACOBIAN_BACKENDS:
        raise ValueError(f"jacobian_backend must be one of {list(_JACOBIAN_BACKENDS)}")
    M, d = particles.shape
    device, dtype = particles.device, particles.dtype
    p = sigma_theta.numel()
    sigma_theta = sigma_theta.to(device=device, dtype=dtype)

    if Sigma_x is None:
        Sigma_x = torch.zeros(M, d, d, device=device, dtype=dtype)
    if U is None:
        U = torch.zeros(M, d, rank, device=device, dtype=dtype)
    if W is None:
        W = torch.zeros(M, p, rank, device=device, dtype=dtype)
    if U.shape != (M, d, rank) or W.shape != (M, p, rank):
        raise ValueError(f"U/W shapes {tuple(U.shape)}/{tuple(W.shape)}, expected {(M, d, rank)}/{(M, p, rank)}")

    mus = torch.empty(M, d, device=device, dtype=dtype)
    trunc_errs = []

    for m in range(M):
        mu_y, J_x, J_theta = _JACOBIAN_BACKENDS[jacobian_backend](
            model=model, mu_x=particles[m], state_shape=state_shape,
            layout=layout, out_dim=out_dim,
        )
        if m == 0 and J_x.dtype != dtype:
            raise TypeError(
                f"dtype mismatch: model gives {J_x.dtype}, particles are {dtype}. "
                f"Cast x0_particles to the model dtype."
            )
        if J_theta.shape[1] != p:
            raise ValueError(f"J_theta has {J_theta.shape[1]} columns, sigma_theta has {p}")

        Sigma_y, U_new, W_new, err = lowrank_moment_step(
            J_x=J_x, J_theta=J_theta, Sigma_x=Sigma_x[m], U=U[m], W=W[m],
            sigma_theta=sigma_theta, rank=rank, oversample=oversample,
            n_power_iter=n_power_iter, generator=generator,
        )
        del J_x, J_theta

        r_eff = U_new.shape[1]
        mus[m].copy_(mu_y.reshape(-1))
        Sigma_x[m].copy_(Sigma_y)
        U[m].zero_()
        W[m].zero_()
        U[m, :, :r_eff].copy_(U_new)
        W[m, :, :r_eff].copy_(W_new)
        trunc_errs.append(err)
        del mu_y, Sigma_y, U_new, W_new

    return mus, Sigma_x, U, W, trunc_errs


# ---------------------------------------------------------------------------
# propagate_fn for uq_propagation.linearized_rollout
# ---------------------------------------------------------------------------

def make_propagate_lowrank(
    rank: int,
    oversample: int = 10,
    n_power_iter: int = 1,
    svd_seed: int = 0,
):
    """
    Build a propagate_fn for uq_propagation.linearized_rollout that stores the
    cross-covariance as rank-`rank` factors (U, W). Pass it together with
    propagation_mode=uqp.PROPAGATION_MODE_LOWRANK.

      rank         : r, columns kept in U and W (Kolmogorov: 512 default
                     choice, 256 if memory matters more).
      oversample   : extra random samples in the range finder, ell = r + oversample.
      n_power_iter : power iterations (1 is enough for these spectra).
      svd_seed     : seed for the range finder's own generator.

    The returned function has the propagate_fn signature and returns
    (mus, Sigmas, Sigma_x, (U, W), diag) with diag = {trunc_err_max,
    trunc_err_mean}; linearized_rollout merges diag into diag_hist.
    """
    if rank < 1:
        raise ValueError("rank must be >= 1.")
    gens: Dict[str, torch.Generator] = {}

    def propagate_fn(
        model: torch.nn.Module,
        particles: Tensor,
        Sigma_x: Optional[Tensor],
        Sigma_xtheta,                  # None or (U, W)
        sigma_theta: Tensor,
        out_dim: int,
        state_shape: Tuple[int, ...],
        layout: Optional[ParamLayout] = None,
        jacobian_backend: str = "vmap",
    ):
        if Sigma_xtheta is None:
            U = W = None
        elif isinstance(Sigma_xtheta, (tuple, list)) and len(Sigma_xtheta) == 2:
            U, W = Sigma_xtheta
        else:
            raise TypeError(
                "Low-rank propagate_fn expects Sigma_xtheta to be None or a (U, W) tuple; got "
                f"{type(Sigma_xtheta).__name__}. A dense Sigma_xtheta_init isn't supported in low-rank mode."
            )
        key = str(particles.device)
        if key not in gens:
            gens[key] = torch.Generator(device=particles.device)
            gens[key].manual_seed(svd_seed)

        mus, Sigma_x, U, W, errs = propagate_lowrank(
            model=model, particles=particles, Sigma_x=Sigma_x, U=U, W=W,
            sigma_theta=sigma_theta, out_dim=out_dim, state_shape=state_shape,
            rank=rank, layout=layout, oversample=oversample,
            n_power_iter=n_power_iter, generator=gens[key],
            jacobian_backend=jacobian_backend,
        )
        diag = dict(trunc_err_max=max(errs), trunc_err_mean=sum(errs) / len(errs))
        return mus, Sigma_x, Sigma_x, (U, W), diag

    propagate_fn.lowrank_config = dict(rank=rank, oversample=oversample,
                                       n_power_iter=n_power_iter, svd_seed=svd_seed)
    return propagate_fn


# ---------------------------------------------------------------------------
# Convenience wrapper (kept so FNO_Kolmogorov_lowrank_test.ipynb runs as-is)
# ---------------------------------------------------------------------------

def lowrank_linearized_rollout(
    model: torch.nn.Module,
    x0_particles: Tensor,
    sigma_theta: Tensor,
    n_steps: int,
    n_local_samples: int,
    out_dim: int,
    state_shape: Tuple[int, ...],
    rank: int,
    oversample: int = 10,
    n_power_iter: int = 1,
    svd_seed: int = 0,
    jacobian_backend: str = "vmap",
    **rollout_kwargs: Any,
) -> Dict[str, Any]:
    """
    uq_propagation.linearized_rollout with make_propagate_lowrank(rank, ...).
    Any other linearized_rollout argument (layout, seed, resample_every,
    reg_eps, reg_rel, state, verbose, ...) passes through. The returned dict
    also carries out["lowrank"] = {rank, oversample, n_power_iter, svd_seed}.
    """
    propagate_fn = make_propagate_lowrank(rank=rank, oversample=oversample,
                                          n_power_iter=n_power_iter, svd_seed=svd_seed)
    out = uqp.linearized_rollout(
        model=model, x0_particles=x0_particles, sigma_theta=sigma_theta,
        n_steps=n_steps, n_local_samples=n_local_samples, out_dim=out_dim,
        state_shape=state_shape, propagate_fn=propagate_fn,
        propagation_mode=PROPAGATION_MODE_LOWRANK,
        jacobian_backend=jacobian_backend, **rollout_kwargs,
    )
    out["lowrank"] = dict(propagate_fn.lowrank_config)
    return out


# ---------------------------------------------------------------------------
# Peak-memory helper
# ---------------------------------------------------------------------------

class PeakMemory:
    """
    Context manager that samples this process's resident memory in a
    background thread and records the peak inside the block.

        with PeakMemory() as pm:
            ...
        print(pm.peak_gb, pm.delta_gb)

    Uses psutil (pip install psutil). Note that on macOS, pages the OS has
    compressed don't count as resident, so under heavy memory pressure this
    understates the true footprint; for runs that fit comfortably it is
    accurate.
    """

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.start_gb = self.peak_gb = self.delta_gb = float("nan")

    def __enter__(self) -> "PeakMemory":
        import psutil  # imported here so the module itself doesn't require it
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._peak = self._proc.memory_info().rss
        self._start = self._peak

        def _watch():
            while not self._stop.is_set():
                self._peak = max(self._peak, self._proc.memory_info().rss)
                time.sleep(self.interval)

        self._thread = threading.Thread(target=_watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._proc.memory_info().rss)
        self.start_gb = self._start / 1e9
        self.peak_gb = self._peak / 1e9
        self.delta_gb = (self._peak - self._start) / 1e9
