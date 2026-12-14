# owner: Janice Adams
"""
Algorithm 2, "Monte Carlo with full (non-linearized) net", for an FNO.

This is the user's "Monte-Carlo method" -- the reference the other two
methods (Algorithm 1 / uq_propagation.propagate_full_gaussian with M=1, and
Algorithm 3 / uq_propagation.linearized_rollout's resampling mode) are
checked against. It never touches the Jacobian machinery: it draws S samples
of (x0, theta) from p0(x, theta) and rolls each one forward through the
*actual* FNO (no linearization at all), exactly per the paper's Eq. 46-47
and Algorithm 2 pseudocode.

Why this doesn't need param_utils.clone_model_with_params per-particle
------------------------------------------------------------------------
Algorithm 2's pseudocode says "Initialize S networks with parameters
{theta^i}" -- conceptually S independent models. Deep-copying the model S
times is wasteful when all we actually need is to mutate one model's
parameters between particles (assign_flat_real_params overwrites in place).
Since particle i's full T-step trajectory only depends on theta^i (fixed for
that particle across the whole rollout, matching the paper's "parameters
don't change during autoregressive rollout" setup), we can assign theta^i
once and then roll that particle forward T steps, before moving to particle
i+1 -- S parameter-assignments total, not S*T, and no S copies of the model
held in memory at once. This matters more the larger the model/state get
(e.g. a Kolmogorov-flow FNO vs. Lorenz-96's <100k params), but it's free
correctness/efficiency either way.

Scope note
----------
`state_shape` is accepted as an arbitrary-length tuple (e.g. (C, N) for a 1D
field, (C, H, W) for a 2D field) -- this module makes no assumption about
spatial dimensionality and is shared unchanged across every FNO system in
this project.
"""

from __future__ import annotations

import copy
import math
import os
import time
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

from .param_utils import ParamLayout, build_param_layout, flatten_params_real, assign_flat_real_params


def sample_initial_states(
    x0_mean: Tensor,           # (d,)
    Sigma_x0: Tensor,          # (d,d)
    n_samples: int,
    reg_eps: float = 1e-8,
    seed: Optional[int] = None,
) -> Tensor:
    """Draw n_samples ~ N(x0_mean, Sigma_x0). Convenience wrapper -- if you
    already have an initial ensemble (e.g. from a saved dataset, as the MLP
    notebook does), skip this and pass your own x0_particles directly into
    monte_carlo_rollout."""
    d = x0_mean.numel()
    device, dtype = x0_mean.device, x0_mean.dtype
    eye = torch.eye(d, device=device, dtype=dtype)
    Sigma_reg = 0.5 * (Sigma_x0 + Sigma_x0.T) + reg_eps * eye
    chol = torch.linalg.cholesky(Sigma_reg)
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    z = torch.randn(n_samples, d, device=device, dtype=dtype, generator=g)
    return x0_mean.unsqueeze(0) + z @ chol.T


@torch.no_grad()
def monte_carlo_rollout(
    model: torch.nn.Module,
    x0_particles: Tensor,             # (S, d) -- d = prod(state_shape)
    sigma_theta: Tensor,              # (p,) per-real-parameter std, diag(Sigma_theta)
    n_steps: int,
    state_shape: Tuple[int, ...],     # e.g. (C, N) for 1D, (C, H, W) for 2D
    layout: Optional[ParamLayout] = None,
    theta_mean: Optional[Tensor] = None,  # defaults to model's current (trained) params
    seed: Optional[int] = None,
    verbose: bool = False,
    verbose_every: int = 100,
    theta_samples: Optional[Tensor] = None,   # (S, p): use these instead of drawing (for validation)
) -> Tensor:
    """
    Algorithm 2: roll S particles forward through the actual (non-linearized)
    FNO, each with its own sampled parameters theta^i ~ N(theta_mean,
    diag(sigma_theta^2)), independent across particles.

    Parameters
    ----------
    x0_particles : (S, d) initial states, one per particle -- sample these
        yourself from p0(x) (e.g. sample_initial_states above, or draw from
        a held-out ensemble/dataset the way the MLP notebook does).
    sigma_theta : (p,) -- same object passed to uq_propagation's Algorithms
        1/3 (e.g. from param_uncertainty.compute_recent_param_stats), so all
        three methods are being asked to agree on the same p0(theta).

    Returns
    -------
    samples_hist : (n_steps+1, S, d) -- samples_hist[0] == x0_particles.
        Feed into empirical_moments_over_time for mu_hist/Sigma_hist, or
        compare directly against uq_propagation.finalize_rollout_state's
        samples_hist from the other two methods.
    """
    if x0_particles.ndim != 2:
        raise ValueError(f"x0_particles must be (S, d), got {tuple(x0_particles.shape)}")
    S, d = x0_particles.shape
    state_numel = math.prod(state_shape)
    if state_numel != d:
        raise ValueError(
            f"state_shape {state_shape} (numel={state_numel}) doesn't match d={d}"
        )

    device, dtype = x0_particles.device, x0_particles.dtype

    if layout is None:
        layout = build_param_layout(model)
    if theta_mean is None:
        theta_mean = flatten_params_real(model, layout=layout).to(device=device, dtype=dtype)
    sigma_theta = sigma_theta.to(device=device, dtype=dtype)
    if sigma_theta.numel() != layout.num_real_params:
        raise ValueError(f"sigma_theta has {sigma_theta.numel()}, expected {layout.num_real_params}")

    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    if theta_samples is None:
        theta_samples = theta_mean.unsqueeze(0) + sigma_theta.unsqueeze(0) * torch.randn(
            S, layout.num_real_params, device=device, dtype=dtype, generator=g,
        )  # (S, p)
    elif tuple(theta_samples.shape) != (S, layout.num_real_params):
        raise ValueError(f"theta_samples must be ({S}, {layout.num_real_params}), got {tuple(theta_samples.shape)}")

    working_model = copy.deepcopy(model)
    working_model.eval()

    # Sanity check rather than a silent .to(dtype=...) cast: casting a model
    # that mixes real and complex parameters is easy to get subtly wrong, and
    # this file can't be executed in an environment with network access to
    # verify it -- safer to require the caller to have already prepared the
    # model (the default is plain float32/complex64, straight out of
    # training; call model.double() once after loading the checkpoint if you
    # want float64/complex128 instead, per uq_jacobians.py's dtype note) than
    # to trust an unverified cast here.
    example_param = next(working_model.parameters())
    example_real_dtype = torch.float64 if example_param.dtype in (torch.float64, torch.complex128) else torch.float32
    if example_real_dtype != dtype:
        raise ValueError(
            f"model parameters are {example_param.dtype}-family but x0_particles/"
            f"sigma_theta are {dtype}. Call model.double() (or .float()) on the "
            f"model so dtypes match before calling monte_carlo_rollout."
        )

    samples_hist = torch.empty(n_steps + 1, S, d, device=device, dtype=dtype)
    samples_hist[0] = x0_particles

    t_start = time.perf_counter()
    for i in range(S):
        assign_flat_real_params(working_model, theta_samples[i], layout=layout)
        x = x0_particles[i].reshape(1, *state_shape).clone()
        for t in range(n_steps):
            x = working_model(x)
            samples_hist[t + 1, i] = x.reshape(-1)
        if verbose and (i % verbose_every == 0 or i == S - 1):
            elapsed = time.perf_counter() - t_start
            per = elapsed / (i + 1)
            print(f"[monte_carlo_rollout] particle {i + 1}/{S}; elapsed {elapsed:.1f}s "
                  f"({per:.2f}s/particle, ~{per * (S - i - 1):.0f}s remaining)")

    return samples_hist


RNG_BLOCK = 1000   # particles per random-number block (see sample_blocks)


def sample_blocks(mean: Tensor, std: Tensor, start: int, stop: int, seed: int, stream: int = 0) -> Tensor:
    """
    Gaussian samples mean + std * z for particles start..stop-1, drawn in fixed blocks of RNG_BLOCK
    particles, block b from its own generator seeded by (seed, stream, b). So particle i's sample
    depends only on (seed, stream, i): not on the total number of particles, the chunk size used
    to compute, or the order of computation. In particular the first N particles of a run with S > N
    particles are exactly a run with N particles (nested MC sizes come for free).
    stream separates independent quantities drawn with the same seed (0: theta, 1: x0).
    """
    p = mean.numel()
    out = []
    for b in range(start // RNG_BLOCK, (stop - 1) // RNG_BLOCK + 1):
        g = torch.Generator().manual_seed((int(seed) << 24) + (int(stream) << 20) + b)
        z = torch.randn(RNG_BLOCK, p, generator=g, dtype=torch.float64)
        lo, hi = max(start, b * RNG_BLOCK) - b * RNG_BLOCK, min(stop, (b + 1) * RNG_BLOCK) - b * RNG_BLOCK
        out.append(z[lo:hi])
    z = torch.cat(out, dim=0).to(dtype=mean.dtype, device=mean.device)
    return mean.reshape(1, -1) + std.reshape(1, -1) * z


def monte_carlo_rollout_batched(
    model: torch.nn.Module,
    x0_mean: Tensor,                  # (d,)
    state_std: Tensor,                # (d,) std of the initial state (zeros: fixed initial state)
    sigma_theta: Tensor,              # (p,) std of the parameters (zeros: fixed parameters)
    n_particles: int,
    n_steps: int,
    state_shape: Tuple[int, ...],
    seed: int,
    layout: Optional[ParamLayout] = None,
    theta_mean: Optional[Tensor] = None,  # defaults to the model's current parameters
    chunk_size: int = 5000,
    verbose: bool = False,
    theta_group_size: int = 1,
) -> Tensor:
    """
    Algorithm 2 (full, non-linearized network), many particles at once: each step evaluates a chunk
    of particles, each with its own parameters, as one batched call (torch.func.vmap over
    functional_call), instead of one particle at a time as in monte_carlo_rollout.

    Samples x0^i ~ N(x0_mean, diag(state_std^2)) and theta^i ~ N(theta_mean, diag(sigma_theta^2)),
    independently, via sample_blocks (stream 1 for x0, stream 0 for theta), so particle i's
    (x0, theta) depend only on (seed, i). Real-valued parameters only (MLPs).

    theta_group_size > 1 gives a NESTED design: consecutive groups of theta_group_size particles
    share one parameter draw (particle i uses parameter draw i // theta_group_size), each with its
    own initial state. Used for the law-of-total-variance split
    Var(x_t) = E_theta[Var(x_t | theta)] + Var_theta(E[x_t | theta]). The default (1) is the usual
    one-draw-per-particle MC, unchanged.

    Returns samples_hist (n_steps + 1, n_particles, d), same layout as monte_carlo_rollout.
    """
    from torch.func import functional_call, vmap

    d = math.prod(state_shape)
    dtype = x0_mean.dtype
    if layout is None:
        layout = build_param_layout(model)
    if any(u.is_complex for u in layout.units):
        raise ValueError("monte_carlo_rollout_batched supports real parameters only")
    if theta_mean is None:
        theta_mean = flatten_params_real(model, layout=layout)
    theta_mean = theta_mean.to(dtype)
    sigma_theta = sigma_theta.to(dtype)
    x0_mean, state_std = x0_mean.reshape(-1).to(dtype), state_std.reshape(-1).to(dtype)

    working_model = copy.deepcopy(model).eval()
    if next(working_model.parameters()).dtype != dtype:
        raise ValueError(f"model parameters are {next(working_model.parameters()).dtype}, x0_mean is {dtype}")

    def step_one(params, x):            # one particle: its own params, its own state
        return functional_call(working_model, params, (x.reshape(1, *state_shape),)).reshape(-1)
    step_batch = vmap(step_one, in_dims=(0, 0))

    samples_hist = torch.empty(n_steps + 1, n_particles, d, dtype=dtype)
    t_start = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_particles, chunk_size):
            stop = min(start + chunk_size, n_particles)
            if theta_group_size == 1:
                theta = sample_blocks(theta_mean, sigma_theta, start, stop, seed, stream=0)    # (c, p)
            else:
                g0, g1 = start // theta_group_size, (stop - 1) // theta_group_size + 1
                draws = sample_blocks(theta_mean, sigma_theta, g0, g1, seed, stream=0)         # (groups, p)
                idx = torch.arange(start, stop) // theta_group_size - g0
                theta = draws[idx]
            params = {u.name: theta[:, u.offset:u.offset + u.numel_real].reshape(stop - start, *u.shape)
                      for u in layout.units}
            x = sample_blocks(x0_mean, state_std, start, stop, seed, stream=1)            # (c, d)
            samples_hist[0, start:stop] = x
            for t in range(n_steps):
                x = step_batch(params, x)
                samples_hist[t + 1, start:stop] = x
            if verbose:
                el = time.perf_counter() - t_start
                print(f"[monte_carlo_rollout_batched] {stop}/{n_particles} particles; {el:.1f}s elapsed, "
                      f"~{el / stop * (n_particles - stop):.0f}s remaining")
    return samples_hist


def empirical_moments_over_time(
    samples_hist: Tensor,      # (T, N, D)
    unbiased: bool = False,
) -> Tuple[Tensor, Tensor]:
    """
    Ported unchanged from the MLP notebook's empirical_moments_over_time
    (Cell 35). Compute empirical mean/covariance at every timestep from a
    Monte Carlo sample history -- the ground-truth trajectory of (mu_t,
    Sigma_t) that Algorithms 1 and 3 are trying to approximate.

    Returns
    -------
    mu_hist    : (T, D)
    Sigma_hist : (T, D, D)
    """
    if samples_hist.ndim != 3:
        raise ValueError(f"samples_hist must be (T,N,D), got {tuple(samples_hist.shape)}")

    T, N, D = samples_hist.shape
    mu_hist = samples_hist.mean(dim=1)
    xc = samples_hist - mu_hist.unsqueeze(1)
    denom = (N - 1) if unbiased and N > 1 else N
    Sigma_hist = torch.matmul(xc.transpose(1, 2), xc) / max(denom, 1)
    Sigma_hist = 0.5 * (Sigma_hist + Sigma_hist.transpose(-1, -2))
    return mu_hist, Sigma_hist


# ---------------------------------------------------------------------------
# Save / load -- extended with n_steps/n_particles/run_label since a single
# trained model can have many different MC rollouts run against it. The
# config-fingerprint dict is opaque here (system-specific model_utils.py
# modules build it, e.g. F/n_modes/hidden_channels/n_layers/dt for
# Lorenz-96), so different systems' path-naming conventions don't need to
# agree with each other.
# ---------------------------------------------------------------------------

def gen_mc_dataset_path(
    config_key: str, n_steps: int, n_particles: int,
    base_dir: str = "Data/Datasets/mc_ensembles/",
    run_label: Optional[str] = None,
) -> str:
    """
    Build (and create) a save directory for a Monte Carlo rollout, encoding
    a caller-supplied config_key (a string fingerprint of the trained
    model's architecture/data settings -- system-specific, e.g. built by a
    system's own model_utils.gen_fno_model_path-style helper) plus
    n_steps/n_particles, so different rollouts (e.g. more particles, a
    longer horizon, a different base config) never collide on disk.

    Args:
        config_key: string identifying the trained model this rollout is
            against (must match whatever was used to save/load that model)
        n_steps, n_particles: rollout settings
        base_dir: root directory to save under
        run_label: optional extra suffix (e.g. a seed number)

    Returns:
        save_dir: str, directory path (created if it doesn't already exist)
    """
    config_dir = f"{config_key}_steps{n_steps}_S{n_particles}"
    if run_label is not None:
        config_dir += f"_{run_label}"

    save_dir = os.path.join(base_dir, config_dir) + "/"
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def save_mc_rollout(
    save_dir: str,
    samples_hist: Tensor,
    meta: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> None:
    """
    Save a Monte Carlo rollout (samples_hist from monte_carlo_rollout) plus
    any metadata worth keeping alongside it (sigma_theta used, seed, x0
    distribution params, etc. -- whatever you want the UQ-comparison
    notebook to be able to sanity-check against without re-deriving it).
    """
    path = os.path.join(save_dir, "mc_samples_hist.pt")
    if os.path.exists(path) and not overwrite:
        print(f"{path} already exists; pass overwrite=True to replace it.")
        return
    torch.save({"samples_hist": samples_hist.detach().cpu(), "meta": meta or {}}, path)
    print(f"Saved: {path}")


def load_mc_rollout(save_dir: str) -> Tuple[Tensor, Dict[str, Any]]:
    """Inverse of save_mc_rollout. Returns (samples_hist, meta)."""
    path = os.path.join(save_dir, "mc_samples_hist.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    payload = torch.load(path, weights_only=False)
    return payload["samples_hist"], payload.get("meta", {})
