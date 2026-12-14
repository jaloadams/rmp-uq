# owner: Janice Adams
"""
FNO analogue of the MLP notebook's "Generalized Rollout Function" section
(Cells 44-50): Algorithm 1 (single-Gaussian propagation, the "theory but bad
in practice" method) and Algorithm 3 (Resampled Moment Propagation, the
"pseudo Monte Carlo" method), both built on the FNO-aware Jacobian helpers in
uq_jacobians.py.

Everything in this file is a near-verbatim port of the notebook -- the
rollout/resampling logic never actually looks at the model, it only calls
propagate_fn(model, particles, Sigma_x, Sigma_xtheta, sigma_theta, out_dim,
state_shape, layout) and manipulates the resulting (M,d)/(M,d,d)/(M,d,p)
tensors. The only FNO-specific pieces are (a) state_shape/layout threaded
through to the Jacobian helpers, and (b) propagate_point_particles /
propagate_full_gaussian calling the FNO-aware one_step_gaussian_pushforward_*
functions from uq_jacobians.py instead of the MLP ones.

Algorithm map (paper Section 6.2 <-> this file <-> user's names)
------------------------------------------------------------------
  Algorithm 1, "Statistical Moments Propagation (Single Gaussian)"
      == propagate_full_gaussian with M=1, resample_every=0
      == user's "theory but bad in practice" method (variance grows
         unboundedly over long horizons -- see paper Section 6.2 discussion)
  Algorithm 3, "Resampled Moment Propagation"
      == propagate_full_gaussian / propagate_point_particles with M>1 and
         resample_every>0, via linearized_rollout's resampling branch
      == user's "pseudo MC method"
  Algorithm 2, full (non-linearized) Monte Carlo -- lives in uq_monte_carlo.py,
      not here, since it never touches the Jacobian machinery at all.

Low-rank cross-covariance (memory)
----------------------------------
propagate_full_gaussian stores each particle's state-parameter
cross-covariance densely, (d, p) per particle -- 2.04 GB per particle for the
Kolmogorov FNO (float32). uq_lowrank.make_propagate_lowrank(rank=r) returns a
drop-in propagate_fn for linearized_rollout that stores it as thin factors
Sigma_xtheta ~= U W^T (U: (d, r), W: (p, r)) and rounds back to rank r after
every step (step-truncation, via a matrix-free randomized SVD). In that mode
the rollout's Sigma_xtheta slot holds a (U, W) tuple instead of a tensor;
everything in this file handles both. Use propagation_mode=
PROPAGATION_MODE_LOWRANK so saved runs are labelled correctly.

Scope note
----------
`state_shape` is threaded through opaquely to uq_jacobians.py as an
arbitrary-length tuple -- this file never unpacks or interprets it, so it's
shared unchanged across every FNO system in this project. gen_uq_rollout_path
below is the one function that used to encode Lorenz-96-specific naming
(forcing constant F); it now takes an opaque `config_key` string instead, so
each system's own model_utils.py owns the fingerprint format and this module
stays system-agnostic.
"""

from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from .param_utils import ParamLayout, build_param_layout, flatten_params_real
from .uq_jacobians import (
    one_step_gaussian_pushforward_full,
    one_step_gaussian_pushforward_from_point_particle,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROPAGATION_MODE_POINT_PARTICLE = "point_particle"
PROPAGATION_MODE_FULL_GAUSSIAN = "full_gaussian"
PROPAGATION_MODE_LOWRANK = "full_gaussian_lowrank"


# ---------------------------------------------------------------------------
# Small helpers (ported unchanged from the MLP notebook, Cell 45)
# ---------------------------------------------------------------------------

def _cpu(t: Tensor) -> Tensor:
    return t.detach().cpu().clone()


def _cpu_optional(t: Optional[Tensor]) -> Optional[Tensor]:
    return _cpu(t) if t is not None else None


def _to_device_optional(t: Optional[Tensor], device: torch.device, dtype: torch.dtype) -> Optional[Tensor]:
    return t.to(device=device, dtype=dtype) if t is not None else None


# The cross-covariance slot is either None, a dense (M, d, p) tensor, or a
# (U, W) tuple of factors (M, d, r) / (M, p, r) from uq_lowrank. These three
# helpers are the only places that need to know the difference.

def _cpu_xt(xt):
    if xt is None:
        return None
    if isinstance(xt, (tuple, list)):
        return tuple(_cpu(t) for t in xt)
    return _cpu(xt)


def _cpu_nocopy(t: Optional[Tensor]) -> Optional[Tensor]:
    """detach + move to CPU WITHOUT cloning (a no-op for a run already on the
    CPU). Used for the large end-of-rollout covariances in to_dict: the
    rollout's own references end when it returns, so a clone would only
    create a second full copy (e.g. ~41 GB of dense cross-covariance at
    M = 20 for Kolmogorov) for no benefit."""
    return t.detach().cpu() if t is not None else None


def _cpu_xt_nocopy(xt):
    if xt is None:
        return None
    if isinstance(xt, (tuple, list)):
        return tuple(_cpu_nocopy(t) for t in xt)
    return _cpu_nocopy(xt)


def _to_device_xt(xt, device: torch.device, dtype: torch.dtype):
    if xt is None:
        return None
    if isinstance(xt, (tuple, list)):
        return tuple(t.to(device=device, dtype=dtype) for t in xt)
    return xt.to(device=device, dtype=dtype)


def _zero_xt_(xt) -> None:
    if xt is None:
        return
    if isinstance(xt, (tuple, list)):
        for t in xt:
            t.zero_()
    else:
        xt.zero_()


def empirical_mean_cov(
    X: Tensor,                        # (N, d)
    unbiased: bool = False,
    Sigmas: Optional[Tensor] = None,  # (N, d, d)
) -> Tuple[Tensor, Tensor]:
    """
    Mean and total covariance of a (weighted) point cloud. If Sigmas is
    given, uses the law of total variance: Sigma_total = between + within.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be (N, d), got {tuple(X.shape)}")
    N, d = X.shape
    if N <= 0:
        raise ValueError("X must contain at least one sample.")
    if Sigmas is not None and Sigmas.shape != (N, d, d):
        raise ValueError(f"Sigmas must have shape {(N, d, d)}, got {tuple(Sigmas.shape)}")

    mu = X.mean(dim=0)
    Xc = X - mu.unsqueeze(0)
    denom = (N - 1) if unbiased and N > 1 else N
    Sigma_between = (Xc.T @ Xc) / max(denom, 1)

    if Sigmas is not None:
        Sigma_within = Sigmas.mean(dim=0)
        Sigma = Sigma_between + Sigma_within
    else:
        Sigma = Sigma_between

    Sigma = 0.5 * (Sigma + Sigma.T)
    return mu, Sigma


def _overlap_ratio(mus: Tensor, Sigmas: Tensor) -> float:
    """Diagnostic: mean inter-particle distance / mean per-dim std. Small
    values flag particle collapse (sample impoverishment) after resampling."""
    with torch.no_grad():
        diffs = mus.unsqueeze(0) - mus.unsqueeze(1)
        mean_dist = diffs.norm(dim=-1).mean().item()
        per_dim_var = Sigmas.diagonal(dim1=-2, dim2=-1)
        mean_std = per_dim_var.mean().sqrt().item()
    return mean_dist / (mean_std + 1e-8)


# ---------------------------------------------------------------------------
# RolloutState
# ---------------------------------------------------------------------------

@dataclass
class RolloutState:
    particles: Tensor
    mu_hist: list
    Sigma_hist: list
    Sigma_xtheta_hist: list
    samples_hist: list
    global_step: int
    rng_state: Tensor
    M: int
    d: int
    n_local_samples: int
    out_dim: int
    reg_eps: float
    resample_every: int
    propagation_mode: str
    Sigma_x: Optional[Tensor]
    Sigma_xtheta: Any          # None, dense (M, d, p) tensor, or (U, W) factors
    diag_hist: list
    reg_rel: float = 0.0
    resumable: bool = True     # False if keep_resume_state=False dropped live covariances
    extras: Dict[str, Any] = field(default_factory=dict)   # optional histories (see linearized_rollout)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "particles": _cpu(self.particles),
            "mu_hist": self.mu_hist,
            "Sigma_hist": self.Sigma_hist,
            "Sigma_xtheta_hist": self.Sigma_xtheta_hist,
            "samples_hist": self.samples_hist,
            "global_step": self.global_step,
            "rng_state": _cpu(self.rng_state),
            "M": self.M,
            "d": self.d,
            "n_local_samples": self.n_local_samples,
            "out_dim": self.out_dim,
            "reg_eps": self.reg_eps,
            "reg_rel": self.reg_rel,
            "resumable": self.resumable,
            "resample_every": self.resample_every,
            "propagation_mode": self.propagation_mode,
            "Sigma_x": _cpu_nocopy(self.Sigma_x),
            "Sigma_xtheta": _cpu_xt_nocopy(self.Sigma_xtheta),
            "diag_hist": self.diag_hist,
            **({"extras": self.extras} if self.extras else {}),
        }

    @classmethod
    def from_dict(cls, state: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> "RolloutState":
        return cls(
            particles=state["particles"].to(device=device, dtype=dtype),
            mu_hist=list(state["mu_hist"]),
            Sigma_hist=list(state["Sigma_hist"]),
            Sigma_xtheta_hist=list(state.get("Sigma_xtheta_hist", [])),
            samples_hist=list(state["samples_hist"]),
            global_step=int(state["global_step"]),
            rng_state=state["rng_state"],
            M=int(state["M"]),
            d=int(state["d"]),
            n_local_samples=int(state["n_local_samples"]),
            out_dim=int(state["out_dim"]),
            reg_eps=float(state["reg_eps"]),
            resample_every=int(state.get("resample_every", 1)),
            propagation_mode=str(state.get("propagation_mode", PROPAGATION_MODE_POINT_PARTICLE)),
            Sigma_x=_to_device_optional(state.get("Sigma_x"), device, dtype),
            Sigma_xtheta=_to_device_xt(state.get("Sigma_xtheta"), device, dtype),
            diag_hist=list(state.get("diag_hist", [])),
            reg_rel=float(state.get("reg_rel", 0.0)),
            resumable=bool(state.get("resumable", True)),
            extras=dict(state.get("extras", {})),
        )


# ---------------------------------------------------------------------------
# Gaussian batch sampler
# ---------------------------------------------------------------------------

def sample_gaussians_batch(
    mus: Tensor,        # (M, d)
    Sigmas: Tensor,     # (M, d, d)
    n_samples: int,
    reg_eps: float = 0.0,
    generator: Optional[torch.Generator] = None,
    reg_rel: float = 1e-6,
    return_diag: bool = False,
):
    """
    Draw n_samples from each of M Gaussian components 𝒩(mus[m], Sigmas[m]).
    Returns samples (M, n_samples, d), or (samples, diag) if return_diag.

    How it samples
    --------------
    Sigmas[m] is symmetrized and eigendecomposed, Sigma = V diag(lam) V^T.
    Negative eigenvalues (float32 roundoff, or covariance-truncation defects)
    are CLIPPED to zero, which gives the nearest positive-semidefinite matrix,
    then a small floor is added:

        lam_used = max(lam, 0) + reg_eps + reg_rel * trace(Sigma_+) / d

    and samples are x = mu + L z with the SYMMETRIC square root
    L = V diag(sqrt(lam_used)) V^T.

    - Clipping instead of Cholesky + reg_eps * I: never fails, and doesn't add
      variance in the healthy directions. (The old approach needed reg_eps
      larger than the most negative eigenvalue, e.g. 1e-2 for Kolmogorov,
      which adds that much variance per pixel at every resample.)
    - Symmetric square root instead of V diag(sqrt(lam)): both give exactly the
      same distribution, but V diag(sqrt(lam)) depends on the arbitrary signs
      and rotations of the eigenvectors, so two runs whose Sigmas differ
      slightly (e.g. dense vs low-rank, same seed) would draw unrelated samples.
      V diag(sqrt(lam)) V^T is unique and continuous in Sigma, so matched runs
      stay matched.
    - reg_rel (relative floor, default 1e-6 of the mean eigenvalue) bounds how
      sensitive sqrt is near zero eigenvalues; it is far below anything
      physical. reg_eps is an optional ABSOLUTE floor, default 0; set it only
      if you deliberately want extra variance (covariance inflation), and
      report it as part of the method if so.

    Cost: one (d, d) eigendecomposition per component, a few seconds at
    d = 4096. Only called at resampling events.

    diag (if return_diag): min_eig (most negative eigenvalue over components,
    before clipping), min_eig_rel (min over components of lam_min / lam_max),
    n_components_clipped.
    """
    if mus.ndim != 2:
        raise ValueError(f"mus must be (M, d), got {tuple(mus.shape)}")
    if Sigmas.ndim != 3:
        raise ValueError(f"Sigmas must be (M, d, d), got {tuple(Sigmas.shape)}")
    M, d = mus.shape
    if Sigmas.shape != (M, d, d):
        raise ValueError(f"Sigmas must have shape {(M, d, d)}, got {tuple(Sigmas.shape)}")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if reg_eps < 0 or reg_rel < 0:
        raise ValueError("reg_eps and reg_rel must be nonnegative.")

    device = mus.device
    dtype = mus.dtype

    Sigmas_sym = 0.5 * (Sigmas + Sigmas.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(Sigmas_sym)                     # (M, d) ascending, (M, d, d)

    lam_min = evals[:, 0]
    lam_max = evals[:, -1]
    rel = lam_min / lam_max.abs().clamp_min(torch.finfo(dtype).tiny)
    diag = dict(
        min_eig=lam_min.min().item(),
        min_eig_rel=rel.min().item(),
        n_components_clipped=int((lam_min < 0).sum().item()),
    )

    evals = evals.clamp_min(0)
    floor = reg_eps + reg_rel * evals.sum(dim=-1, keepdim=True) / d  # (M, 1)
    evals = evals + floor
    L = (evecs * evals.sqrt().unsqueeze(-2)) @ evecs.transpose(-1, -2)   # symmetric Sigma^{1/2}
    del evecs

    z = torch.randn(M, n_samples, d, device=device, dtype=dtype, generator=generator)
    samples = mus[:, None, :] + torch.matmul(z, L.transpose(-1, -2))
    return (samples, diag) if return_diag else samples


# ---------------------------------------------------------------------------
# Propagation functions
# ---------------------------------------------------------------------------

def propagate_full_gaussian(
    model: torch.nn.Module,
    particles: Tensor,                   # (M, d)
    Sigma_x: Optional[Tensor],           # (M, d, d)
    Sigma_xtheta: Optional[Tensor],      # (M, d, p)
    sigma_theta: Tensor,                 # (p,)
    out_dim: int,
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    jacobian_backend: str = "loop",
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Full first-order Gaussian recursion (Algorithm 1's inner step; also used
    for Algorithm 3 between resampling events). Sigma_x / Sigma_xtheta
    accumulate across steps, reset to zero only at resampling events (handled
    by the caller, linearized_rollout).

    jacobian_backend: "loop" (default) or "vmap", passed straight through to
        uq_jacobians.one_step_gaussian_pushforward_full -- see that module's
        "Choosing a Jacobian backend" docstring section. "mlp_batched": all
        particles at once, with the closed-form Leaky-ReLU MLP Jacobians of
        uq_coherence.mlp_jacobians (the ones the linearization-error tracker
        uses) instead of autograd one particle at a time. Same result to
        round-off; much less per-particle overhead for small networks.
        Leaky-ReLU MLPs only (uqcore.mlp.MLP, optionally in a RegressionModule).
    """
    M = particles.shape[0]
    device = particles.device
    dtype = particles.dtype
    d = out_dim
    p = sigma_theta.numel()

    if Sigma_x is None:
        Sigma_x = torch.zeros(M, d, d, device=device, dtype=dtype)
    if Sigma_xtheta is None:
        Sigma_xtheta = torch.zeros(M, d, p, device=device, dtype=dtype)

    if jacobian_backend == "mlp_batched":
        return _propagate_full_gaussian_mlp_batched(model, particles, Sigma_x, Sigma_xtheta, sigma_theta,
                                                    out_dim, state_shape, layout)

    mus = torch.empty(M, d, device=device, dtype=dtype)

    for m in range(M):
        mu_y, Sigma_y, _, Sigma_ytheta = one_step_gaussian_pushforward_full(
            model=model,
            mu_x=particles[m],
            Sigma_x=Sigma_x[m],
            sigma_theta=sigma_theta,
            Sigma_xtheta=Sigma_xtheta[m],
            state_shape=state_shape,
            layout=layout,
            out_dim=out_dim,
            verbose=False,
            jacobian_backend=jacobian_backend,
        )
        mus[m].copy_(mu_y)
        Sigma_x[m].copy_(Sigma_y)
        Sigma_xtheta[m].copy_(Sigma_ytheta)
        del mu_y, Sigma_y, Sigma_ytheta

    return mus, Sigma_x, Sigma_x, Sigma_xtheta


@torch.no_grad()
def _propagate_full_gaussian_mlp_batched(
    model: torch.nn.Module,
    particles: Tensor,                   # (M, d)
    Sigma_x: Tensor,                     # (M, d, d), updated in place
    Sigma_xtheta: Tensor,                # (M, d, p), updated in place
    sigma_theta: Tensor,                 # (p,)
    out_dim: int,
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    chunk: int = 256,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    propagate_full_gaussian with jacobian_backend="mlp_batched": the same update (Eqs. 53, 54),
    J_x and J_theta for a chunk of particles at once from uq_coherence.mlp_jacobians (closed form for
    Leaky-ReLU MLPs, the parameter ordering of param_utils' layout), and one batched forward pass for
    the means.
    """
    from .uq_coherence import mlp_jacobians
    from .uq_linerr import MLPSpec

    M = particles.shape[0]
    device, dtype = particles.device, particles.dtype
    d = out_dim
    if layout is None:
        layout = build_param_layout(model)
    spec = MLPSpec(model, layout, dtype, device)
    if spec.d != d or spec.p != sigma_theta.numel():
        raise ValueError(f"model has d={spec.d}, p={spec.p}; rollout has d={d}, p={sigma_theta.numel()}")

    model.eval()
    mus = model(particles.reshape(M, *state_shape)).reshape(M, d).to(dtype)
    sig = sigma_theta.to(device=device, dtype=dtype)
    var = sig.square()
    for i0 in range(0, M, chunk):
        sl = slice(i0, min(M, i0 + chunk))
        Jx, Jt = mlp_jacobians(spec, particles[sl])                  # (m, d, d), (m, d, p)
        JxS = Jx @ Sigma_xtheta[sl]                                 # (m, d, p)
        cross = JxS @ Jt.transpose(1, 2)                            # (m, d, d)
        Jtw = Jt * sig
        Sy = Jx @ Sigma_x[sl] @ Jx.transpose(1, 2) + Jtw @ Jtw.transpose(1, 2) + cross + cross.transpose(1, 2)
        Sigma_x[sl] = 0.5 * (Sy + Sy.transpose(1, 2))
        Sigma_xtheta[sl] = JxS + Jt * var
        del Jx, Jt, JxS, cross, Jtw, Sy
    return mus, Sigma_x, Sigma_x, Sigma_xtheta


def propagate_point_particles(
    model: torch.nn.Module,
    particles: Tensor,                   # (M, d)
    Sigma_x: Optional[Tensor],           # ignored
    Sigma_xtheta: Optional[Tensor],      # ignored
    sigma_theta: Tensor,                 # (p,)
    out_dim: int,
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    jacobian_backend: str = "loop",
) -> Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
    """
    Point-particle / independent-parameter specialization (Algorithm 3's
    default inner step): each particle is a point mass, Sigma_y = J_theta
    diag(sigma_theta^2) J_theta^T.

    jacobian_backend: "loop" (default) or "vmap", passed straight through to
        uq_jacobians.one_step_gaussian_pushforward_from_point_particle.
    """
    M = particles.shape[0]
    mus_list, Sigmas_list = [], []

    for m in range(M):
        mu_y, Sigma_y = one_step_gaussian_pushforward_from_point_particle(
            model=model,
            x_point=particles[m],
            sigma_theta=sigma_theta,
            state_shape=state_shape,
            layout=layout,
            out_dim=out_dim,
            verbose=False,
            jacobian_backend=jacobian_backend,
        )
        mus_list.append(mu_y)
        Sigmas_list.append(Sigma_y)

    mus = torch.stack(mus_list, dim=0)
    Sigmas = torch.stack(Sigmas_list, dim=0)
    return mus, Sigmas, None, None


# ---------------------------------------------------------------------------
# Main rollout function -- Algorithm 1 (M=1, resample_every=0) and
# Algorithm 3 (M>1, resample_every>0) both run through this.
# ---------------------------------------------------------------------------

def linearized_rollout(
    model: torch.nn.Module,
    x0_particles: Tensor,                        # (M, d)
    sigma_theta: Tensor,                         # (p,)
    n_steps: int,
    n_local_samples: int,
    out_dim: int,
    state_shape: Tuple[int, ...],
    propagate_fn: Callable = propagate_point_particles,
    propagation_mode: str = PROPAGATION_MODE_POINT_PARTICLE,
    layout: Optional[ParamLayout] = None,
    Sigma_x_init: Optional[Tensor] = None,
    Sigma_xtheta_init: Optional[Tensor] = None,
    reg_eps: float = 0.0,
    seed: Optional[int] = None,
    state: Optional[Dict[str, Any]] = None,
    resample_every: int = 1,
    store_sigma_xtheta_hist: bool = False,
    verbose: bool = False,
    verbose_every: int = 10,
    jacobian_backend: str = "loop",
    reg_rel: float = 1e-6,
    eig_warn_tol: float = 1e-3,
    keep_resume_state: bool = True,
    crosscov_reset_every: int = 0,
    cov_reset_every: int = 0,
    neglect_crosscov: bool = False,
    store_local_cov_hist: bool = False,
    extra_diagnostics: bool = False,
    crosscov_mean_every: int = 0,
    linearization_check_every: int = 0,
    linearization_check_draws: int = 8,
    resample_rule: str = "fixed",
    linerr_track: bool = False,
    linerr_tol: float = 0.1,
    linerr_quantile: float = 0.9,
    linerr_chunk: int = 128,
    linerr_measure: str = "coord",
    coh_track: bool = False,
    coh_horizons: Tuple[int, ...] = (5, 10, 20),
    coh_measure: bool = False,
    coh_window_max: int = 8,
    coh_gate_q: float = 0.0,
    coh_gate_h: int = 10,
    resample_steps: Optional[Tuple[int, ...]] = None,
) -> Dict[str, Any]:
    """
    Ported unchanged from the MLP notebook's linearized_rollout (Cell 49),
    plus a `state_shape` argument threaded through to the FNO-aware
    propagate_fn / Jacobian helpers, and `layout` so the parameter layout is
    computed once and reused across every step rather than rebuilt per call.

    Recovers each of the paper's settings via the same knobs as the MLP code:

      Algorithm 1 (single Gaussian): propagate_fn=propagate_full_gaussian,
          M=1, resample_every=0.
      Algorithm 3 (Resampled Moment Propagation): propagate_fn=
          propagate_point_particles (or propagate_full_gaussian for the GMM
          variant), M>1, resample_every=N>0. n_local_samples=1 draws exactly
          one sample per Gaussian component at each resampling event (the
          paper's "sample one-per-gaussian", guarantees no lineage is fully
          lost); n_local_samples>1 implements "sample as GMM" (pool L samples
          per component, subsample M -- can drop lineages, see paper Section
          6.2.1's discussion of sample impoverishment).

    jacobian_backend: "loop" (default) or "vmap", passed straight through to
        every propagate_fn call this step -- see uq_jacobians.py's "Choosing
        a Jacobian backend" docstring section. Switching this doesn't change
        propagate_fn's numerical output, only how each step's Jacobian gets
        computed.

    Resampling (sample_gaussians_batch): negative eigenvalues of each local
    covariance are clipped to zero and samples use the symmetric square root.
        reg_eps      : absolute variance floor added at resampling, default 0
                       (the old Cholesky approach needed ~1e-2 here; clipping
                       doesn't). Nonzero = deliberate covariance inflation.
        reg_rel      : relative floor, reg_rel * trace(Sigma)/d, default 1e-6.
        eig_warn_tol : warn if any local covariance has
                       lambda_min / lambda_max < -eig_warn_tol before clipping
                       -- i.e. clipping is fixing more than roundoff, which
                       would point to a real defect (e.g. too small a rank in
                       low-rank mode). Default 1e-3.

    keep_resume_state: whether the returned state keeps what's needed to
        resume this run later (state=...): the current Sigma_x and
        Sigma_xtheta. These only carry information when the run ends partway
        through a resampling window (or never resamples); at a resample they
        are zero anyway. With False, both are dropped from the returned state
        -- the dense cross-covariance is M * d * p numbers (~41 GB at M = 20
        for Kolmogorov), and save_uq_rollout would write it to disk -- and,
        if they carried information, the state is marked resumable=False so
        passing it back as state=... raises instead of silently restarting
        from zero covariance. Histories, particles and RNG state are kept, so
        plotting and saving work the same. Default True (resumable).

    Reset / ablation options (all off by default; defaults reproduce the paper's Algorithm 3):
        crosscov_reset_every : on steps that do NOT resample, zero only the state-parameter
                               cross-covariance every this many steps (keep Sigma_x). Isolates
                               the cost of the cross-covariance reset from resampling.
        cov_reset_every      : on steps that do NOT resample, zero BOTH Sigma_x and the
                               cross-covariance every this many steps without moving the particles
                               (discards the accumulated local variance; illustration only).
        neglect_crosscov     : zero the cross-covariance after every step (state-parameter
                               dependence ignored throughout; parameters effectively independent
                               at each step).
      All three need propagate_full_gaussian (or the low-rank propagate_fn). resample_every=0
      means never resample.

    Optional outputs (only added to the returned state when enabled, under state["extras"]):
        store_local_cov_hist      : per-particle local covariances Sigma^i_t, (M, d, d) per step,
                                    after any reset. With samples_hist (the particle means) this
                                    defines the predicted mixture (1/M) sum_i N(x^i_t, Sigma^i_t).
        extra_diagnostics         : per-step diag_hist entries: local covariance size before any
                                    reset (local_tr_mean / local_tr_max / local_min_eig), normalized
                                    cross-covariance size (crosscov_corr_mean, in [0, 1]), the
                                    total-variance split after the step (tr_between = spread of the
                                    particle means, tr_within = mean local covariance trace), and
                                    flags for resets.
        crosscov_mean_every       : every this many steps, store the mean over particles of
                                    Sigma^i_{x,theta} (d, p), after any reset -- the algorithm's
                                    Cov(x_t, theta), to compare with Monte Carlo.
        linearization_check_every : every this many steps, the Leaky ReLU activation-flip fraction
                                    under draws from the local Gaussians and the parameter
                                    distribution (uq_diagnostics.activation_flip_fraction; MLPs only),
                                    using linearization_check_draws draws.
      Diagnostic random draws use their own generator, so they never change the rollout itself.

    Resampling rule / linearization-error tracking (uq_linerr.py; Leaky-ReLU MLPs, dense
    propagate_full_gaussian only). Defaults reproduce the fixed schedule exactly and compute nothing extra.
        resample_rule   : "fixed" (default) -- resample every resample_every steps (the paper's tau).
                          "linerr" -- resample when the linerr_quantile-quantile over particles of the
                          predicted per-particle variance error eps^i exceeds linerr_tol; resample_every > 0
                          then acts as a backstop (also resample after that many steps since the last
                          resample), 0 = no backstop.
        linerr_track    : with resample_rule="fixed", compute and record eps^i anyway (diagnostic only;
                          the schedule is unchanged). Implied by resample_rule="linerr".
        linerr_tol, linerr_quantile : trigger threshold and quantile (1.0 = any particle).
        linerr_chunk    : particles per batch in the error computation (bounds working memory).
        linerr_measure  : error measure the trigger uses: "coord" (default; max over coordinates, below) or
                          "trace" (|ln(tr(Sigma + E) / tr Sigma)|, independent of the dimension). Both are
                          logged either way (diag linerr_eps_coord_q / linerr_eps_trace_q, extras
                          linerr_eps_coord_hist / linerr_eps_trace_hist); linerr_eps_* and linerr_eps_hist
                          are in the trigger's measure.
      eps^i_t = max_c |ln((Sigma^i_t + E^i_t)_cc / (Sigma^i_t)_cc)|, E^i the predicted covariance error
      since the particle's last reset (inf if the predicted variance is non-positive). Recorded per step in
      diag_hist (linerr_eps_q / _median / _max, linerr_min_margin, linerr_since) and, per particle, in
      extras["linerr_eps_hist"] (one (M,) tensor per step, before any reset).

    Cross-covariance ("coherence") loss of the cropped reset (uq_coherence.py; diagnostic only, dense
    propagate_full_gaussian; the schedule is unchanged). Defaults compute nothing extra.
        coh_track      : every step, predict the state variance a reset at the end of this step would remove
                         (frozen Jacobians over each horizon in coh_horizons), normalized by the mixture
                         covariance: diag_hist coh_q_h<h> (global, whitened), coh_qtr_h<h> (trace ratio),
                         coh_qi_med_h<h> / coh_qi_q90_h<h> (over particles); per particle in
                         extras["coh_q_hist"] (one (M, n_horizons, 2) tensor per step: [q_i, qpos_i]).
        coh_measure    : also measure it with the true Jacobians: cumulative deficit vs the joint propagation
                         (diag_hist coh_cum_q / coh_cum_qtr / coh_cum_slog) and, per resampling event,
                         predicted vs realized loss at each horizon (extras["coh_summary"]["records"]).
                         Costs one extra (M, d, p) block, plus one per open window (at most coh_window_max;
                         0 = no windows). Also the per-particle error of the local covariance caused by the
                         chopping since the particle's last reset, eps^i (same definition as linerr's eps, with the
                         coherence deficit in place of E): extras["coh_eps_hist"] / ["coh_slog_hist"], one (M,)
                         tensor per step (before any reset).
        Each horizon also gets coh_qpos_h<h> / coh_qneg_h<h>: the deficit is indefinite, so the positive part
        (variance a reset removes) and negative part (variance it adds) of the whitened deficit are reported.
      Not carried across a resumed rollout (the tracker restarts from zero).

    Further resampling rules (experiments; schedule decided per step, all particles together):
        resample_rule="coherence" : resample when coh_qpos_h<coh_gate_h> <= coh_gate_q (the reset would remove
                         at most that fraction of the mixture variance, whitened, over coh_gate_h steps);
                         resample_every > 0 is a backstop (also resample after that many steps since the last
                         resample), 0 = no backstop. Implies coh_track.
        resample_rule="steps"     : resample exactly at the stored indices in resample_steps (a reset "at r"
                         happens at the end of step r, so stored index r is the first point mass); for
                         piecewise schedules, e.g. tau = 20 until t = 2, then tau = 1.

    propagate_fn may return a 5th element, a dict of per-step diagnostics
    (the low-rank propagate_fn reports its rounding error this way); it is
    merged into diag_hist. diag_hist entries also record step_seconds, and at
    resampling events min_eig / min_eig_rel / n_components_clipped.
    """
    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative.")
    if not isinstance(resample_every, int):
        raise ValueError("resample_every must be an integer.")
    if resample_every < 0:
        raise ValueError("resample_every must be nonnegative (0 = never resample).")
    if propagate_fn is propagate_point_particles and resample_every != 1:
        # propagate_point_particles ignores Sigma_x / Sigma_xtheta and returns
        # (mus, Sigmas, None, None): on a step that doesn't resample, the
        # particles move to the means and that step's covariance is thrown
        # away. Only resample_every=1 uses every covariance it computes.
        raise ValueError(
            f"propagate_point_particles with resample_every={resample_every} silently drops the "
            "covariance accumulated between resampling events (it never carries Sigma_x / "
            "Sigma_xtheta forward). Use resample_every=1, or propagate_fn=propagate_full_gaussian "
            "to accumulate covariance between resamples."
        )
    for _name, _val in (("crosscov_reset_every", crosscov_reset_every), ("cov_reset_every", cov_reset_every),
                        ("crosscov_mean_every", crosscov_mean_every),
                        ("linearization_check_every", linearization_check_every)):
        if not isinstance(_val, int) or _val < 0:
            raise ValueError(f"{_name} must be a nonnegative integer.")
    if resample_rule not in ("fixed", "linerr", "coherence", "steps"):
        raise ValueError(f"resample_rule must be 'fixed', 'linerr', 'coherence' or 'steps', got {resample_rule!r}")
    if resample_rule == "coherence":
        coh_track = True
        coh_horizons = tuple(sorted(set(int(h) for h in coh_horizons) | {int(coh_gate_h)}))
        if coh_gate_q < 0:
            raise ValueError("coh_gate_q must be nonnegative.")
    if resample_rule == "steps":
        if resample_steps is None:
            raise ValueError("resample_rule='steps' needs resample_steps (stored indices of the resets).")
        _steps_set = {int(r) for r in resample_steps}
    use_linerr = resample_rule == "linerr" or bool(linerr_track)
    if use_linerr:
        if propagate_fn is not propagate_full_gaussian:
            raise ValueError("linearization-error tracking needs propagate_fn=propagate_full_gaussian "
                             "(dense Sigma_x and Sigma_xtheta).")
        if not (0.0 < linerr_quantile <= 1.0) or linerr_tol <= 0:
            raise ValueError("need 0 < linerr_quantile <= 1 and linerr_tol > 0.")
        if linerr_measure not in ("coord", "trace"):
            raise ValueError(f"linerr_measure must be 'coord' or 'trace', got {linerr_measure!r}")
    if (coh_track or coh_measure) and propagate_fn is not propagate_full_gaussian:
        raise ValueError("coherence tracking needs propagate_fn=propagate_full_gaussian (dense Sigma_x and Sigma_xtheta).")
    if (crosscov_reset_every or cov_reset_every or neglect_crosscov) and propagate_fn is propagate_point_particles:
        raise ValueError("crosscov_reset_every / cov_reset_every / neglect_crosscov need a propagate_fn that "
                         "carries Sigma_x and the cross-covariance (propagate_full_gaussian or low-rank).")
    # resample_every need not divide n_steps -- a trailing partial chunk (not
    # ending on a resampling event) is fine for a single, non-resumed call;
    # the only place that mattered was the post-loop Sigma_xtheta handling
    # below, which now checks whether the last step actually resampled
    # instead of assuming it always did.
    if state is None:
        M_init = x0_particles.shape[0]
        if Sigma_x_init is not None and (Sigma_x_init.ndim != 3 or Sigma_x_init.shape[0] != M_init):
            raise ValueError(f"Sigma_x_init must have shape (M, d, d) where M={M_init}, got {tuple(Sigma_x_init.shape)}")
        if isinstance(Sigma_xtheta_init, Tensor) and (Sigma_xtheta_init.ndim != 3 or Sigma_xtheta_init.shape[0] != M_init):
            raise ValueError(f"Sigma_xtheta_init must have shape (M, d, p) where M={M_init}, got {tuple(Sigma_xtheta_init.shape)}")

    if layout is None:
        layout = build_param_layout(model)

    device = x0_particles.device
    dtype = x0_particles.dtype
    sigma_theta = sigma_theta.to(device=device, dtype=dtype)

    if state is None:
        M, d = x0_particles.shape

        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)

        particles = x0_particles.clone()

        Sigma_x = Sigma_x_init.to(device=device, dtype=dtype).clone() if Sigma_x_init is not None else None
        Sigma_xtheta = _to_device_xt(Sigma_xtheta_init, device, dtype)
        if Sigma_xtheta is not None:   # never mutate the caller's tensors in place
            Sigma_xtheta = (tuple(t.clone() for t in Sigma_xtheta)
                            if isinstance(Sigma_xtheta, tuple) else Sigma_xtheta.clone())

        mu0, Sigma0 = empirical_mean_cov(particles, Sigmas=Sigma_x, unbiased=False)

        rollout_state = RolloutState(
            particles=particles,
            mu_hist=[_cpu(mu0)],
            Sigma_hist=[_cpu(Sigma0)],
            Sigma_xtheta_hist=[_cpu_xt(Sigma_xtheta)] if store_sigma_xtheta_hist else [],
            samples_hist=[_cpu(particles)],
            global_step=0,
            rng_state=g.get_state(),
            M=M, d=d,
            n_local_samples=n_local_samples,
            out_dim=out_dim,
            reg_eps=reg_eps,
            resample_every=resample_every,
            propagation_mode=propagation_mode,
            Sigma_x=Sigma_x,
            Sigma_xtheta=Sigma_xtheta,
            diag_hist=[],
            reg_rel=reg_rel,
        )
    else:
        if not state.get("resumable", True):
            raise ValueError(
                "This rollout state can't be resumed: it was produced with keep_resume_state=False "
                "and ended partway through a resampling window, so its covariances were dropped. "
                "Rerun with keep_resume_state=True to make a resumable state."
            )
        saved_mode = state.get("propagation_mode", PROPAGATION_MODE_POINT_PARTICLE)
        if saved_mode != propagation_mode:
            warnings.warn(
                f"Resuming with propagation_mode='{propagation_mode}' but checkpoint "
                f"was saved with '{saved_mode}'. Ensure propagate_fn matches."
            )
        rollout_state = RolloutState.from_dict(state, device=device, dtype=dtype)
        M, d = rollout_state.M, rollout_state.d
        g = torch.Generator(device=device)
        g.set_state(rollout_state.rng_state.to(device="cpu"))

    particles = rollout_state.particles
    Sigma_x = rollout_state.Sigma_x
    Sigma_xtheta = rollout_state.Sigma_xtheta
    p = sigma_theta.numel()

    extras = rollout_state.extras
    if store_local_cov_hist and "local_cov_hist" not in extras:
        extras["local_cov_hist"] = [_cpu(Sigma_x) if Sigma_x is not None else torch.zeros(M, d, d, dtype=dtype)]
    if crosscov_mean_every and "crosscov_mean_hist" not in extras:
        extras["crosscov_mean_hist"] = []          # list of (global_step, (d, p) tensor)
    if linearization_check_every:
        from .uq_diagnostics import activation_flip_fraction
        theta_flat = flatten_params_real(model, layout=layout).to(dtype)
        g_diag = torch.Generator().manual_seed((seed if seed is not None else 0) + 7_777_777)
    tr_sigma_theta = float((sigma_theta.double() ** 2).sum())
    tracker = None
    if use_linerr:
        from .uq_linerr import LinErrTracker
        tracker = LinErrTracker(model, layout, M, d, p, dtype, device, chunk=linerr_chunk, measure=linerr_measure)
        if "linerr_E" in extras:                       # resuming mid-window
            tracker.Exx = extras["linerr_E"][0].to(device=device, dtype=dtype)
            tracker.Ext = extras["linerr_E"][1].to(device=device, dtype=dtype)
        extras.setdefault("linerr_eps_hist", [])
        extras.setdefault("linerr_eps_coord_hist", [])
        extras.setdefault("linerr_eps_trace_hist", [])
        extras.setdefault("linerr_since", 0)

    coh = None
    if coh_track or coh_measure:
        from .uq_coherence import CoherenceTracker
        coh = CoherenceTracker(model, layout, M, d, p, dtype, device, horizons=coh_horizons,
                               measure=coh_measure, window_max=coh_window_max, chunk=linerr_chunk,
                               state_shape=state_shape, out_dim=out_dim, jacobian_backend=jacobian_backend)
        extras.setdefault("coh_q_hist", [])
        extras.setdefault("coh_since", 0)

    start_time = datetime.now()

    for local_step_idx in range(n_steps):
        if verbose and (local_step_idx % verbose_every == 0 or local_step_idx == n_steps - 1):
            print(
                f"[linearized_rollout] global step {rollout_state.global_step}, "
                f"chunk step {local_step_idx}/{n_steps}; elapsed: {datetime.now() - start_time}"
            )

        lin_diag = None
        if linearization_check_every and rollout_state.global_step % linearization_check_every == 0:
            lin_diag = activation_flip_fraction(model, layout, particles, Sigma_x, sigma_theta, theta_flat,
                                                n_draws=linearization_check_draws, generator=g_diag)

        t_step = time.perf_counter()
        linerr_pre = tracker.prepare(particles, Sigma_x, Sigma_xtheta, sigma_theta) if tracker is not None else None
        coh_pre = coh.prepare(particles, Sigma_xtheta, sigma_theta) if coh is not None else None
        out = propagate_fn(
            model=model,
            particles=particles,
            Sigma_x=Sigma_x,
            Sigma_xtheta=Sigma_xtheta,
            sigma_theta=sigma_theta,
            out_dim=out_dim,
            state_shape=state_shape,
            layout=layout,
            jacobian_backend=jacobian_backend,
        )
        step_prop_mus, step_prop_Sigmas, Sigma_x, Sigma_xtheta = out[:4]
        step_diag = dict(out[4]) if len(out) > 4 and out[4] is not None else {}
        step_diag["step_seconds"] = time.perf_counter() - t_step

        coh_diag = {}
        if coh is not None:
            coh_diag, coh_qi = coh.after_step(coh_pre, step_prop_mus, Sigma_x, Sigma_xtheta)
            extras["coh_q_hist"].append(coh_qi.detach().cpu().float())
            if coh.eps_last is not None:
                extras.setdefault("coh_eps_hist", []).append(coh.eps_last.detach().cpu().float())
                extras.setdefault("coh_slog_hist", []).append(coh.slog_last.detach().cpu().float())
            extras["coh_since"] = int(extras["coh_since"]) + 1
            del coh_pre

        if neglect_crosscov:
            _zero_xt_(Sigma_xtheta)

        linerr_diag = {}
        if tracker is not None:
            with torch.no_grad():
                eps = tracker.update(linerr_pre, Sigma_x)
                if neglect_crosscov:
                    tracker.reset(cov=False, crosscov=True)
                eps_np = eps.detach().cpu().double().numpy()
                eps_q = float(np.quantile(eps_np, linerr_quantile, method="higher"))
                extras["linerr_since"] = int(extras["linerr_since"]) + 1
                linerr_diag = dict(linerr_eps_q=eps_q, linerr_eps_median=float(np.median(eps_np)),
                                   linerr_eps_max=float(eps_np.max()),
                                   linerr_min_margin=float(linerr_pre["min_margin"].min()),
                                   linerr_since=int(extras["linerr_since"]))
                for _nm, _e in (("coord", tracker.eps_coord), ("trace", tracker.eps_trace)):
                    _en = _e.detach().cpu().double().numpy()
                    linerr_diag[f"linerr_eps_{_nm}_q"] = float(np.quantile(_en, linerr_quantile, method="higher"))
                    linerr_diag[f"linerr_eps_{_nm}_median"] = float(np.median(_en))
                    extras[f"linerr_eps_{_nm}_hist"].append(_e.detach().cpu().float())
                extras["linerr_eps_hist"].append(eps.detach().cpu().float())
            del linerr_pre

        # Mixture-level versions of both errors (whitened by the mixture covariance before any reset):
        # lin = mean predicted linearization error of the local covariances (linerr's E), coh = cumulative
        # cross-covariance deficit (uq_coherence, coh_measure), tot = both. <k>_mix_lnr_mean / _min / _max: log
        # variance ratios corrected / algorithm (> 0 = too narrow); <k>_mix_eps = max |log ratio| (inf if the
        # corrected covariance is not positive definite).
        mix_diag = {}
        if tracker is not None or (coh is not None and coh.measure):
            from .uq_coherence import mixture_cov, inv_sqrt, mixture_log_ratios
            with torch.no_grad():
                Smix_ = mixture_cov(step_prop_mus, Sigma_x)
                W_ = inv_sqrt(Smix_)
                parts = {}
                if tracker is not None:
                    parts["lin"] = tracker.Exx.mean(0)
                if coh is not None and coh.measure:
                    parts["coh"] = coh.L_cum.mean(0)
                if len(parts) == 2:
                    parts["tot"] = parts["lin"] + parts["coh"]
                for k_, Lb_ in parts.items():
                    lr_, ok_ = mixture_log_ratios(W_, Lb_)
                    mix_diag[f"{k_}_mix_lnr_mean"] = float(lr_.mean()) if ok_ else float("nan")
                    mix_diag[f"{k_}_mix_lnr_min"] = float(lr_.min()) if ok_ else float("nan")
                    mix_diag[f"{k_}_mix_lnr_max"] = float(lr_.max()) if ok_ else float("nan")
                    mix_diag[f"{k_}_mix_eps"] = float(lr_.abs().max()) if ok_ else float("inf")

        pre_diag = {}
        if extra_diagnostics and Sigma_x is not None:
            with torch.no_grad():
                tr = Sigma_x.diagonal(dim1=-2, dim2=-1).sum(-1)                       # (M,)
                pre_diag = dict(local_tr_mean=tr.mean().item(), local_tr_max=tr.max().item(),
                                local_min_eig=torch.linalg.eigvalsh(0.5 * (Sigma_x + Sigma_x.transpose(-1, -2)))[:, 0].min().item())
                if isinstance(Sigma_xtheta, Tensor):
                    xt_norm = Sigma_xtheta.flatten(1).norm(dim=1)                    # (M,)
                    corr = xt_norm / (tr.clamp_min(0) * tr_sigma_theta).sqrt().clamp_min(1e-300)
                    pre_diag["crosscov_corr_mean"] = corr.mean().item()
                    pre_diag["crosscov_fro_mean"] = xt_norm.mean().item()

        overlap = _overlap_ratio(step_prop_mus, step_prop_Sigmas)

        # Schedule on the run's global step (not this call's chunk index), so a
        # rollout resumed via state=... resamples at the same steps as one
        # uninterrupted run. For a fresh run global_step == local_step_idx here.
        if resample_rule == "fixed":
            should_resample = resample_every > 0 and (rollout_state.global_step + 1) % resample_every == 0
        elif resample_rule == "linerr":
            should_resample = (linerr_diag["linerr_eps_q"] > linerr_tol
                               or (resample_every > 0 and extras["linerr_since"] >= resample_every))
        elif resample_rule == "coherence":
            should_resample = (coh_diag[f"coh_qpos_h{coh_gate_h}"] <= coh_gate_q
                               or (resample_every > 0 and extras["coh_since"] >= resample_every))
        else:
            should_resample = (rollout_state.global_step + 1) in _steps_set

        if not should_resample:
            particles = step_prop_mus
            diag = dict(resampled=False)
            gs1 = rollout_state.global_step + 1
            if cov_reset_every and gs1 % cov_reset_every == 0:
                Sigma_x.zero_()                    # aliases step_prop_Sigmas; already consumed above
                _zero_xt_(Sigma_xtheta)
                diag["cov_reset"] = True
                if tracker is not None:
                    tracker.reset()
                    extras["linerr_since"] = 0
            elif crosscov_reset_every and gs1 % crosscov_reset_every == 0:
                _zero_xt_(Sigma_xtheta)
                diag["crosscov_reset"] = True
                if tracker is not None:
                    tracker.reset(cov=False, crosscov=True)
        else:
            local_samples, eig_diag = sample_gaussians_batch(
                mus=step_prop_mus, Sigmas=step_prop_Sigmas,
                n_samples=n_local_samples, reg_eps=reg_eps, reg_rel=reg_rel,
                generator=g, return_diag=True,
            )
            if eig_diag["min_eig_rel"] < -eig_warn_tol:
                warnings.warn(
                    f"[linearized_rollout] global step {rollout_state.global_step}: local covariance has "
                    f"lambda_min/lambda_max = {eig_diag['min_eig_rel']:.2e} (< -{eig_warn_tol:g}) before "
                    f"clipping -- more than roundoff. Check the covariance propagation "
                    f"(e.g. raise the rank in low-rank mode)."
                )
            if verbose and eig_diag["n_components_clipped"] > 0:
                print(f"[linearized_rollout] resample: clipped negative eigenvalues in "
                      f"{eig_diag['n_components_clipped']}/{M} components; min eig {eig_diag['min_eig']:.3e} "
                      f"(relative {eig_diag['min_eig_rel']:.2e})")
            pooled_samples = local_samples.reshape(M * n_local_samples, d)
            perm = torch.randperm(M * n_local_samples, device=device, generator=g)
            keep_idx = perm[:M]
            particles = pooled_samples[keep_idx]

            component_idx = keep_idx // n_local_samples
            offspring = torch.bincount(component_idx, minlength=M)
            n_unique = (offspring > 0).sum().item()
            ess = float(M ** 2) / float((offspring ** 2).sum().item())

            diag = dict(
                resampled=True, n_unique=n_unique, ess=ess,
                offspring_max=offspring.max().item(),
                offspring_zero=(offspring == 0).sum().item(),
                **eig_diag,
            )

            if coh is not None:
                coh.on_reset(Sigma_xtheta, step=rollout_state.global_step + 1,   # stored index of the reset
                             parent_idx=component_idx)
                extras["coh_since"] = 0

            # Reset to point masses (in place; step_prop_Sigmas aliases
            # Sigma_x and was already consumed by the sampler above).
            if Sigma_x is not None:
                Sigma_x.zero_()
            _zero_xt_(Sigma_xtheta)
            if tracker is not None:
                tracker.reset()
                extras["linerr_since"] = 0

        diag.update(step_diag)
        diag.update(linerr_diag)
        diag.update(coh_diag)
        diag.update(mix_diag)
        diag.update(step=local_step_idx, overlap_ratio=overlap)
        if extra_diagnostics:
            diag.update(pre_diag)
            with torch.no_grad():
                pc = particles - particles.mean(dim=0, keepdim=True)
                diag["tr_between"] = (pc ** 2).sum(dim=1).mean().item()
                diag["tr_within"] = (Sigma_x.diagonal(dim1=-2, dim2=-1).sum(-1).mean().item()
                                     if Sigma_x is not None else 0.0)
        if lin_diag is not None:
            diag.update(lin_diag)
        rollout_state.diag_hist.append(diag)
        if store_local_cov_hist:
            extras["local_cov_hist"].append(_cpu(Sigma_x) if Sigma_x is not None else torch.zeros(M, d, d, dtype=dtype))
        if crosscov_mean_every and (rollout_state.global_step + 1) % crosscov_mean_every == 0 and isinstance(Sigma_xtheta, Tensor):
            extras["crosscov_mean_hist"].append((rollout_state.global_step + 1, _cpu(Sigma_xtheta.mean(dim=0))))

        mu_t, Sigma_t = empirical_mean_cov(particles, Sigmas=Sigma_x, unbiased=False)
        rollout_state.mu_hist.append(_cpu(mu_t))
        rollout_state.Sigma_hist.append(_cpu(Sigma_t))
        if store_sigma_xtheta_hist:
            rollout_state.Sigma_xtheta_hist.append(_cpu_xt(Sigma_xtheta))
        rollout_state.samples_hist.append(_cpu(particles))
        rollout_state.global_step += 1

    # Sigma_xtheta is only actually zero here if the very last step of this
    # call was itself a resampling event (see should_resample inside the loop
    # above, and propagate_full_gaussian's post-resample zeroing) -- with
    # resample_every no longer required to divide n_steps, that's not
    # guaranteed anymore. When it's false, Sigma_xtheta is genuinely
    # nonzero/load-bearing (it's what the *next* propagate_fn call would need
    # for its cross-covariance term), so keep it rather than discarding it --
    # this matters for a later state=... resumption, not for mu_hist/
    # Sigma_hist, which are already finalized above regardless.
    if resample_rule == "fixed":
        last_step_resampled = (
            resample_every > 0 and n_steps > 0 and rollout_state.global_step % resample_every == 0
        )
    else:
        last_step_resampled = bool(n_steps > 0 and rollout_state.diag_hist[-1].get("resampled"))
    rollout_state.particles = particles
    rollout_state.Sigma_x = Sigma_x
    rollout_state.Sigma_xtheta = None if last_step_resampled else Sigma_xtheta
    if tracker is not None:
        if keep_resume_state and not last_step_resampled:
            extras["linerr_E"] = (_cpu(tracker.Exx), _cpu(tracker.Ext))
        else:
            extras.pop("linerr_E", None)
        del tracker
    if coh is not None:
        extras["coh_summary"] = coh.summary()
        del coh
    if not keep_resume_state:
        # Covariances still carry information unless the run just resampled
        # (then they're zero) or there are none (point-particle mode).
        carries_info = (not last_step_resampled) and (Sigma_x is not None or Sigma_xtheta is not None)
        rollout_state.Sigma_x = None
        rollout_state.Sigma_xtheta = None
        if carries_info:
            rollout_state.resumable = False
    rollout_state.rng_state = g.get_state()
    return rollout_state.to_dict()


def finalize_rollout_state(state: Dict[str, Any]) -> Tuple[Tensor, Tensor, Tensor]:
    """mu_hist: (T+1,d), Sigma_hist: (T+1,d,d), samples_hist: (T+1,M,d)."""
    mu_hist = torch.stack(state["mu_hist"], dim=0)
    Sigma_hist = torch.stack(state["Sigma_hist"], dim=0)
    samples_hist = torch.stack(state["samples_hist"], dim=0)
    return mu_hist, Sigma_hist, samples_hist


# ---------------------------------------------------------------------------
# Save / load -- same pattern as uq_monte_carlo.gen_mc_dataset_path (an
# opaque, caller-supplied config_key fingerprint baked into the directory
# name so different runs never collide), extended with the settings that
# distinguish one Algorithm-1/3 run from another: propagation_mode, M,
# n_local_samples, resample_every, n_steps. Algorithm 1 (M=1,
# resample_every=0) and Algorithm 3 (M>1, resample_every>0) runs against the
# same model therefore always land in different directories automatically.
#
# What gets saved is the full `state` dict linearized_rollout returns (not
# just the finalized mu_hist/Sigma_hist/samples_hist) -- that dict also
# carries rng_state and the current Sigma_x/particles, so a saved rollout can
# either be finalize_rollout_state()'d for plotting, or handed back into
# linearized_rollout(..., state=loaded_state) to resume/extend it for more
# steps, exactly like the MLP notebook's chunked-rollout pattern (Cells
# 61-62: save state, reload, continue for more steps).
# ---------------------------------------------------------------------------

def gen_uq_rollout_path(
    config_key: str,
    propagation_mode: str, M: int, n_local_samples: int, resample_every: int, n_steps: int,
    base_dir: str = "Data/Datasets/uq_rollouts/",
    run_label: Optional[str] = None,
    rank: Optional[int] = None,
) -> str:
    """
    Build (and create) a save directory for an Algorithm 1 or 3 rollout,
    encoding a caller-supplied config_key (must match whatever the trained
    model was saved/loaded under -- system-specific, e.g. built by a
    system's own model_utils.py) plus the propagation settings that
    distinguish this run from any other against the same model.
    """
    config_dir = (
        f"{config_key}_{propagation_mode}_M{M}_L{n_local_samples}"
        f"_RS{resample_every}_steps{n_steps}"
    )
    if rank is not None:            # low-rank cross-covariance runs
        config_dir += f"_rank{rank}"
    if run_label is not None:
        config_dir += f"_{run_label}"

    save_dir = os.path.join(base_dir, config_dir) + "/"
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def save_uq_rollout(
    save_dir: str,
    state: Dict[str, Any],
    meta: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> None:
    """
    Save the full rollout state dict from linearized_rollout, plus any
    metadata worth keeping alongside it (sigma_theta used, seed, x0
    distribution params -- state itself doesn't carry sigma_theta, since
    it's an input to propagate_fn rather than part of the rollout state).
    """
    path = os.path.join(save_dir, "rollout_state.pt")
    if os.path.exists(path) and not overwrite:
        print(f"{path} already exists; pass overwrite=True to replace it.")
        return
    torch.save({"state": state, "meta": meta or {}}, path)
    print(f"Saved: {path}")


def load_uq_rollout(save_dir: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Inverse of save_uq_rollout. Returns (state, meta)."""
    path = os.path.join(save_dir, "rollout_state.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    payload = torch.load(path, weights_only=False)
    return payload["state"], payload.get("meta", {})
