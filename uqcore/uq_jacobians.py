# owner: Janice Adams
"""
FNO analogue of Cell 38 in UQ_Propagation_via_Leaky_ReLU_Linearization.ipynb
(the "One-step push forward helper methods" section): computes the combined
Jacobian J = [J_x  J_theta] of the trained network at a point, and the
one-step Gaussian moment pushforward (paper Eqs. 40-44) built on top of it.

What changed relative to the MLP version, and why
---------------------------------------------------
1. State shape. The MLP's state is already a flat (d,) vector, so mu_x goes
   straight into model(x.unsqueeze(0)). An FNO's state is a field with a
   channel axis -- (1, *state_shape) in neuralop.models.FNO's convention,
   e.g. (1, C, N) for a 1D field (see systems/lorenz96/sys_utils/
   dataset_utils.py's generate_fno_pairs) or (1, C, H, W) for a 2D field. We
   keep the *external* interface identical to the MLP code -- mu_x is still
   a flat (d,) vector with d = prod(state_shape) -- and reshape internally
   via `state_shape`, so everything downstream (moment equations,
   propagate_*, linearized_rollout) is unchanged from the MLP notebook and
   doesn't need to know it's talking to an FNO, let alone how many spatial
   dimensions that FNO operates over. `state_shape` is accepted as an
   arbitrary-length tuple for exactly this reason -- this module makes no
   assumption about spatial dimensionality.

2. Parameter dtype. FNO spectral-conv weights are complex; everything else
   is real. J_theta needs one real column per *real scalar degree of freedom*
   in theta, so complex parameters contribute two columns (real part, imag
   part) via param_utils' layout -- see param_utils.py's docstring for why
   `grad.real` / `grad.imag` are exactly the right two columns (PyTorch's
   complex-autograd convention), not an approximation.

3. Parameter count and output dimension -- the actual scaling knobs. Both
   J_theta helpers below compute the Jacobian by looping over `out_dim`
   scalar outputs and calling torch.autograd.grad once per output (one
   backward pass per output scalar). That's cheap when out_dim is small (10
   for Lorenz-96's N=10 ring) but the cost is O(out_dim) backward passes
   *and* J_theta itself is a dense (out_dim, layout.num_real_params) tensor
   -- both scale directly with the state's spatial resolution, independent
   of parameter count. A 64x64 field (out_dim=4096) is >400x more backward
   passes per Jacobian evaluation than Lorenz-96, and a few GB per J_theta
   even at a modest parameter budget. At Lorenz-96 scale (<100k params,
   out_dim=10) this direct, dense approach is exactly right and already
   validated against Lorenz-63/KS. At larger out_dim (e.g. 2D Kolmogorov
   flow) it becomes the bottleneck well before parameter count does -- see
   "Choosing a Jacobian backend" below for the vmap-batched alternative that
   addresses the compute side of this (not the separate, still-unsolved
   memory side -- dense (d,d) Sigma storage in uq_propagation.py's Algorithms
   1/3 is its own wall regardless of which backend computes the Jacobian).

Dtype note
----------
The combined Jacobian is computed in whatever dtype mu_x is passed in as, and
that dtype must match the model's parameters (a float64 input against a
float32/complex64 model, or vice versa, will error or silently upcast/
downcast inside the FNO's FFT ops). This project runs entirely in float32
(complex64 for the spectral weights) by default, matching how the FNO is
trained -- no explicit dtype promotion needed anywhere in the UQ pipeline.
Stick to float32 -- there's no accuracy reason to reach for float64 here, and
`model.double()` is a trap for this model in particular: it only casts
tensors where `t.is_floating_point()` is True, which is False for complex
tensors, so a spectral-conv layer's complex64 weights are silently left at
complex64 while everything else becomes float64/complex128, and the next
forward pass errors ("expected ComplexDouble but found ComplexFloat") inside
the FFT ops. Promoting those weights correctly needs an explicit walk over
`.parameters()`/`.buffers()` casting complex tensors by hand -- there's no
practical upside to doing that here, so this module doesn't attempt it.

Choosing a Jacobian backend
-----------------------------
Two interchangeable implementations of "compute J_x / J_theta at a point"
exist below, both returning identical shapes/values (up to float32 roundoff):

  "loop" (default, _compute_jacobians_wrt_x_and_theta /
      _compute_jacobian_wrt_theta_only): one torch.autograd.grad call per
      output scalar, O(out_dim) sequential backward passes. This is the
      original, thoroughly-validated implementation (Lorenz-63/KS, and now
      systems/kolmogorov/verify_2d_jacobians.ipynb's finite-difference check) --
      safe, unsurprising, but the O(out_dim) loop is the scaling bottleneck
      flagged above.

  "vmap" (_compute_jacobians_wrt_x_and_theta_vmap /
      _compute_jacobian_wrt_theta_only_vmap): the same Jacobian via a single
      torch.func.jacrev call instead of the Python loop -- jacrev internally
      vmaps the backward pass over all out_dim output directions at once,
      so it's one vectorized batched backward rather than out_dim sequential
      ones. This addresses the compute-time side of the bottleneck (not the
      O(d^2) dense-Sigma memory wall in uq_propagation.py, which is a
      separate problem a faster Jacobian doesn't fix). Implemented via
      torch.func.functional_call over a *real-only* flattened parameter
      vector (reconstructing each complex spectral-conv weight as
      torch.complex(real_slice, imag_slice) inside the traced function)
      rather than differentiating jacrev directly through complex leaf
      tensors -- sidesteps relying on torch.func's complex-tensor support,
      and guarantees the exact same Wirtinger real/imag column convention as
      the loop backend (see param_utils.py's docstring) since both leaves
      handed to jacrev are always real.

  Select via the `jacobian_backend` argument on one_step_gaussian_pushforward_full
  / one_step_gaussian_pushforward_from_point_particle (and threaded from
  there up through uq_propagation.py's propagate_full_gaussian /
  propagate_point_particles / linearized_rollout) -- defaults to "loop"
  everywhere, so nothing changes for existing callers unless you opt in.
  Not yet independently verified by execution in this environment (no torch
  here to run it) -- systems/kolmogorov/verify_2d_jacobians.ipynb's backend-
  comparison cell is the place to check "vmap" against both finite
  differences and the "loop" backend before trusting it for real UQ runs.

Which object is "model" here
-----------------------------
Pass the *LightningModule* (lightning_modules.FNORegressionModule instance,
e.g. `lit_module` from a system's model_utils.load_fno_model), not the raw
`lit_module.model` FNO submodule. FNORegressionModule.forward normalizes,
calls the FNO, then denormalizes -- that's the map whose Jacobian you
actually want (consistent with .rollout(), and with what the model was
trained to do). input_mean / input_std are registered as buffers, not
nn.Parameters, so they're correctly excluded from build_param_layout /
theta automatically; you don't need to do anything special, just don't
accidentally hand in `lit_module.model` instead of `lit_module`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
from torch.func import functional_call, jacrev

from .param_utils import ParamLayout, build_param_layout, flatten_params_real, ordered_params


################################################################################
# Helper: state + parameter Jacobians (full Gaussian recursion)
################################################################################

def _compute_jacobians_wrt_x_and_theta(
    model: torch.nn.Module,
    mu_x: Tensor,                  # (d,) flat state, d = prod(state_shape)
    state_shape: Tuple[int, ...],  # e.g. (C, N) for 1D, (C, H, W) for 2D --
                                    # how to reshape mu_x for model(x)
    layout: Optional[ParamLayout] = None,
    out_dim: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    FNO analogue of the MLP notebook's _compute_jacobians_wrt_x_and_theta.

    Returns
    -------
    mu_y    : (d,)
    J_x     : (d, d)
    J_theta : (d, layout.num_real_params)
    """
    model.eval()
    model.zero_grad(set_to_none=True)

    if layout is None:
        layout = build_param_layout(model)
    params = ordered_params(model, layout)
    if len(params) == 0:
        raise ValueError("No trainable parameters found in model.parameters().")

    device = mu_x.device
    dtype = mu_x.dtype

    if out_dim is None:
        out_dim = mu_x.numel()
    if mu_x.shape != (out_dim,):
        raise ValueError(f"mu_x shape {tuple(mu_x.shape)}, expected ({out_dim},)")
    state_numel = math.prod(state_shape)
    if state_numel != out_dim:
        raise ValueError(
            f"state_shape {state_shape} (numel={state_numel}) doesn't match out_dim={out_dim}"
        )

    x = mu_x.to(device=device, dtype=dtype).clone().reshape(1, *state_shape)
    x.requires_grad_(True)

    y = model(x)                                   # (1, *state_shape), real-valued
    y_flat = y.reshape(-1)                          # (out_dim,)
    mu_y = y_flat.detach().clone()

    J_x = torch.empty((out_dim, out_dim), device=device, dtype=dtype)
    J_theta = torch.empty((out_dim, layout.num_real_params), device=device, dtype=dtype)

    for i in range(out_dim):
        gi = y_flat[i]
        grads = torch.autograd.grad(
            gi,
            [x] + params,
            retain_graph=(i < out_dim - 1),
            create_graph=False,
            allow_unused=False,
        )

        J_x[i].copy_(grads[0].reshape(-1).to(dtype))

        off = 0
        for unit, g in zip(layout.units, grads[1:]):
            n = g.numel()
            if unit.is_complex:
                # PyTorch complex-autograd convention: grad.real = dg_i/dRe(theta),
                # grad.imag = dg_i/dIm(theta) -- see param_utils.py docstring.
                J_theta[i, off:off + n].copy_(g.real.reshape(-1).to(dtype))
                J_theta[i, off + n:off + 2 * n].copy_(g.imag.reshape(-1).to(dtype))
                off += 2 * n
            else:
                J_theta[i, off:off + n].copy_(g.reshape(-1).to(dtype))
                off += n

    return mu_y, J_x, J_theta


################################################################################
# Helper: parameter Jacobian only (point/particle recursion)
################################################################################

def _compute_jacobian_wrt_theta_only(
    model: torch.nn.Module,
    mu_x: Tensor,                  # (d,)
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    out_dim: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """
    FNO analogue of the MLP notebook's _compute_jacobian_wrt_theta_only.

    Returns
    -------
    mu_y    : (d,)
    J_theta : (d, layout.num_real_params)
    """
    model.eval()
    model.zero_grad(set_to_none=True)

    if layout is None:
        layout = build_param_layout(model)
    params = ordered_params(model, layout)
    if len(params) == 0:
        raise ValueError("No trainable parameters found in model.parameters().")

    device = mu_x.device
    dtype = mu_x.dtype

    if out_dim is None:
        out_dim = mu_x.numel()
    if mu_x.shape != (out_dim,):
        raise ValueError(f"mu_x shape {tuple(mu_x.shape)}, expected ({out_dim},)")
    state_numel = math.prod(state_shape)
    if state_numel != out_dim:
        raise ValueError(
            f"state_shape {state_shape} (numel={state_numel}) doesn't match out_dim={out_dim}"
        )

    x = mu_x.to(device=device, dtype=dtype).clone().reshape(1, *state_shape)
    # No requires_grad_ on x here -- we only need d(output)/d(theta), matching
    # the MLP notebook's theta-only helper (used by the point-particle mode,
    # where Sigma_x is always 0 so J_x is never needed).

    y = model(x)
    y_flat = y.reshape(-1)
    mu_y = y_flat.detach().clone()

    J_theta = torch.empty((out_dim, layout.num_real_params), device=device, dtype=dtype)

    for i in range(out_dim):
        gi = y_flat[i]
        grads = torch.autograd.grad(
            gi,
            params,
            retain_graph=(i < out_dim - 1),
            create_graph=False,
            allow_unused=False,
        )

        off = 0
        for unit, g in zip(layout.units, grads):
            n = g.numel()
            if unit.is_complex:
                J_theta[i, off:off + n].copy_(g.real.reshape(-1).to(dtype))
                J_theta[i, off + n:off + 2 * n].copy_(g.imag.reshape(-1).to(dtype))
                off += 2 * n
            else:
                J_theta[i, off:off + n].copy_(g.reshape(-1).to(dtype))
                off += n

    return mu_y, J_theta


################################################################################
# vmap/jacrev backend -- alternative to the sequential-loop functions above.
# See this module's "Choosing a Jacobian backend" docstring section for the
# design (real-only functional_call reconstruction, why that sidesteps
# torch.func's complex-tensor support, and what this does/doesn't fix).
################################################################################

def _reconstruct_params_from_flat(
    flat_theta: Tensor,
    layout: ParamLayout,
    param_dtypes: Dict[str, torch.dtype],
) -> Dict[str, Tensor]:
    """
    Functional inverse of param_utils.flatten_params_real: build a
    {name: tensor} dict from a flat real vector, for use with
    torch.func.functional_call (no in-place mutation, unlike
    param_utils.assign_flat_real_params -- functional_call needs a fresh
    dict of tensors that are still attached to flat_theta's autograd graph,
    not a mutated copy of the model's own parameters). Reconstructs each
    complex parameter as torch.complex(real_slice, imag_slice) from two real
    slices of flat_theta -- see the module docstring for why that's exactly
    right, not an approximation.
    """
    params: Dict[str, Tensor] = {}
    for unit in layout.units:
        n = math.prod(unit.shape) if unit.shape else 1
        dtype = param_dtypes[unit.name]
        if unit.is_complex:
            real_part = flat_theta[unit.offset:unit.offset + n].reshape(unit.shape)
            imag_part = flat_theta[unit.offset + n:unit.offset + 2 * n].reshape(unit.shape)
            real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
            params[unit.name] = torch.complex(
                real_part.to(real_dtype), imag_part.to(real_dtype),
            ).to(dtype)
        else:
            params[unit.name] = flat_theta[unit.offset:unit.offset + n].reshape(unit.shape).to(dtype)
    return params


def _make_functional_forward(model: torch.nn.Module, layout: ParamLayout,
                              param_dtypes: Dict[str, torch.dtype],
                              state_shape: Tuple[int, ...]):
    """
    Build f(flat_theta, x_flat) -> y_flat: a pure function of two *real*
    leaf tensors, suitable for torch.func.jacrev. Reconstructs the model's
    parameters from flat_theta (see _reconstruct_params_from_flat) and runs
    the forward pass via torch.func.functional_call rather than mutating
    model in place -- buffers (input_mean/input_std) aren't in the returned
    dict, so functional_call falls through to the model's own registered
    buffer values for those, unchanged.
    """
    def f(flat_theta: Tensor, x_flat: Tensor) -> Tensor:
        params = _reconstruct_params_from_flat(flat_theta, layout, param_dtypes)
        x = x_flat.reshape(1, *state_shape)
        y = functional_call(model, params, (x,))
        return y.reshape(-1)
    return f


def _validate_state_shape(mu_x: Tensor, state_shape: Tuple[int, ...], out_dim: Optional[int]) -> int:
    """Shared shape validation, factored out of both loop and vmap backends."""
    if out_dim is None:
        out_dim = mu_x.numel()
    if mu_x.shape != (out_dim,):
        raise ValueError(f"mu_x shape {tuple(mu_x.shape)}, expected ({out_dim},)")
    state_numel = math.prod(state_shape)
    if state_numel != out_dim:
        raise ValueError(
            f"state_shape {state_shape} (numel={state_numel}) doesn't match out_dim={out_dim}"
        )
    return out_dim


def _compute_jacobians_wrt_x_and_theta_vmap(
    model: torch.nn.Module,
    mu_x: Tensor,                  # (d,) flat state, d = prod(state_shape)
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    out_dim: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    vmap/jacrev backend for _compute_jacobians_wrt_x_and_theta -- same
    inputs, same (mu_y, J_x, J_theta) shapes/convention, computed via a
    single torch.func.jacrev(f, argnums=(0, 1)) call instead of an
    out_dim-iteration Python loop. See "Choosing a Jacobian backend" in this
    module's docstring.
    """
    model.eval()

    if layout is None:
        layout = build_param_layout(model)
    if len(layout.units) == 0:
        raise ValueError("No trainable parameters found in model.parameters().")
    param_dtypes = {name: p.dtype for name, p in model.named_parameters()}

    device = mu_x.device
    dtype = mu_x.dtype
    out_dim = _validate_state_shape(mu_x, state_shape, out_dim)

    x_flat = mu_x.to(device=device, dtype=dtype).clone()
    flat_theta = flatten_params_real(model, layout=layout).to(device=device)

    f = _make_functional_forward(model, layout, param_dtypes, state_shape)

    with torch.no_grad():
        mu_y = f(flat_theta, x_flat).detach().clone()

    J_theta, J_x = jacrev(f, argnums=(0, 1))(flat_theta, x_flat)

    return mu_y, J_x.to(dtype), J_theta.to(dtype)


def _compute_jacobian_wrt_theta_only_vmap(
    model: torch.nn.Module,
    mu_x: Tensor,                  # (d,)
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    out_dim: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """
    vmap/jacrev backend for _compute_jacobian_wrt_theta_only -- same
    inputs/outputs, computed via torch.func.jacrev(f, argnums=0) (theta
    only, matching the loop backend's choice not to track x's grad here
    either -- see that function's docstring).
    """
    model.eval()

    if layout is None:
        layout = build_param_layout(model)
    if len(layout.units) == 0:
        raise ValueError("No trainable parameters found in model.parameters().")
    param_dtypes = {name: p.dtype for name, p in model.named_parameters()}

    device = mu_x.device
    dtype = mu_x.dtype
    out_dim = _validate_state_shape(mu_x, state_shape, out_dim)

    x_flat = mu_x.to(device=device, dtype=dtype).clone()
    flat_theta = flatten_params_real(model, layout=layout).to(device=device)

    f = _make_functional_forward(model, layout, param_dtypes, state_shape)

    with torch.no_grad():
        mu_y = f(flat_theta, x_flat).detach().clone()

    J_theta = jacrev(f, argnums=0)(flat_theta, x_flat)

    return mu_y, J_theta.to(dtype)


_JACOBIAN_BACKENDS = {
    "loop": _compute_jacobians_wrt_x_and_theta,
    "vmap": _compute_jacobians_wrt_x_and_theta_vmap,
}
_THETA_ONLY_BACKENDS = {
    "loop": _compute_jacobian_wrt_theta_only,
    "vmap": _compute_jacobian_wrt_theta_only_vmap,
}


################################################################################
# Full one-step Gaussian pushforward (paper Eqs. 41-44 / Algorithm 1's inner step)
################################################################################

def one_step_gaussian_pushforward_full(
    model: torch.nn.Module,
    mu_x: Tensor,                    # (d,)
    Sigma_x: Tensor,                 # (d,d)
    sigma_theta: Tensor,             # (p,)  p = layout.num_real_params
    Sigma_xtheta: Tensor,            # (d,p)
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    out_dim: Optional[int] = None,
    verbose: bool = False,
    jacobian_backend: str = "loop",
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Ported unchanged (numerically) from the MLP notebook's
    one_step_gaussian_pushforward_full -- only the Jacobian call underneath
    is FNO-specific. Implements Eq. 43 (state covariance) and Eq. 44
    (cross-covariance) from the paper.

    jacobian_backend: "loop" (default) or "vmap" -- see this module's
        "Choosing a Jacobian backend" docstring section. Both compute the
        same J_x/J_theta; "vmap" trades the O(out_dim) sequential-backward
        loop for a single batched torch.func.jacrev call.
    """
    if jacobian_backend not in _JACOBIAN_BACKENDS:
        raise ValueError(f"jacobian_backend must be one of {list(_JACOBIAN_BACKENDS)}, got {jacobian_backend!r}")
    mu_y, J_x, J_theta = _JACOBIAN_BACKENDS[jacobian_backend](
        model=model, mu_x=mu_x, state_shape=state_shape, layout=layout, out_dim=out_dim,
    )

    device = J_x.device
    dtype = J_x.dtype
    d = J_x.shape[0]
    p = J_theta.shape[1]

    if Sigma_x.shape != (d, d):
        raise ValueError(f"Sigma_x shape {tuple(Sigma_x.shape)}, expected ({d},{d})")
    if Sigma_xtheta.shape != (d, p):
        raise ValueError(f"Sigma_xtheta shape {tuple(Sigma_xtheta.shape)}, expected ({d},{p})")
    if sigma_theta.numel() != p:
        raise ValueError(f"sigma_theta has {sigma_theta.numel()}, expected {p}")

    Sigma_x = Sigma_x.to(device=device, dtype=dtype)
    Sigma_xtheta = Sigma_xtheta.to(device=device, dtype=dtype)
    sigma_theta = sigma_theta.to(device=device, dtype=dtype)
    var_theta = sigma_theta.square()

    Sigma_x_term = J_x @ Sigma_x @ J_x.T

    J_theta_weighted = J_theta * sigma_theta.unsqueeze(0)
    Sigma_theta_term = J_theta_weighted @ J_theta_weighted.T
    del J_theta_weighted

    Jx_Sxt = J_x @ Sigma_xtheta
    cross_term = Jx_Sxt @ J_theta.T

    Sigma_ytheta = Jx_Sxt + J_theta * var_theta.unsqueeze(0)
    Sigma_y = Sigma_x_term + Sigma_theta_term + cross_term + cross_term.T
    Sigma_y = 0.5 * (Sigma_y + Sigma_y.T)

    if verbose:
        print("||Sigma_x_term||_F     =", torch.linalg.norm(Sigma_x_term).item())
        print("||Sigma_theta_term||_F =", torch.linalg.norm(Sigma_theta_term).item())
        print("||cross_term+T||_F     =", torch.linalg.norm(cross_term + cross_term.T).item())
        print("avg state variance     =", torch.diag(Sigma_y).mean().item())
        print("avg theta variance     =", var_theta.mean().item())
        print("avg |x-theta cov|      =", Sigma_ytheta.abs().mean().item())

    return mu_y, Sigma_y, J_x, Sigma_ytheta


################################################################################
# Point pushforward for particle method (Algorithm 3's inner step)
################################################################################

def one_step_gaussian_pushforward_from_point_particle(
    model: torch.nn.Module,
    x_point: Tensor,                  # (d,)
    sigma_theta: Tensor,              # (p,)
    state_shape: Tuple[int, ...],
    layout: Optional[ParamLayout] = None,
    out_dim: Optional[int] = None,
    verbose: bool = False,
    jacobian_backend: str = "loop",
) -> Tuple[Tensor, Tensor]:
    """
    Ported unchanged from the MLP notebook. Deterministic-state /
    independent-parameter specialization (Sigma_x = 0, Sigma_xtheta = 0):

        Sigma_y = J_theta diag(sigma_theta^2) J_theta^T

    jacobian_backend: "loop" (default) or "vmap" -- see one_step_gaussian_
        pushforward_full's docstring / this module's "Choosing a Jacobian
        backend" section.
    """
    if jacobian_backend not in _THETA_ONLY_BACKENDS:
        raise ValueError(f"jacobian_backend must be one of {list(_THETA_ONLY_BACKENDS)}, got {jacobian_backend!r}")
    mu_y, J_theta = _THETA_ONLY_BACKENDS[jacobian_backend](
        model=model, mu_x=x_point, state_shape=state_shape, layout=layout, out_dim=out_dim,
    )

    device = J_theta.device
    dtype = J_theta.dtype
    p = J_theta.shape[1]

    if sigma_theta.numel() != p:
        raise ValueError(f"sigma_theta has {sigma_theta.numel()}, expected {p}")

    sigma_theta = sigma_theta.to(device=device, dtype=dtype)

    J_theta_weighted = J_theta * sigma_theta.unsqueeze(0)   # (d,p)
    Sigma_y = J_theta_weighted @ J_theta_weighted.T          # (d,d)
    Sigma_y = 0.5 * (Sigma_y + Sigma_y.T)

    if verbose:
        var_theta = sigma_theta.square()
        print("||Sigma_theta_term||_F =", torch.linalg.norm(Sigma_y).item())
        print("avg state variance     =", torch.diag(Sigma_y).mean().item())
        print("avg theta variance     =", var_theta.mean().item())

    return mu_y, Sigma_y
