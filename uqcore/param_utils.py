# owner: Janice Adams
"""
Flatten / assign utilities for FNO parameters, extending
old/legacy_mlp's assign_flat_params (and the implicit flat-vector convention
used everywhere in the MLP UQ notebook) to handle complex-valued parameters.

Why this file exists
---------------------
The MLP UQ code (UQ_Propagation_via_Leaky_ReLU_Linearization notebook) treats
theta as a flat REAL vector: every nn.Parameter in the model is real, so
`torch.autograd.grad(output_i, params)` already returns real-valued gradient
tensors, and flattening/concatenating them into a single J_theta column is
trivial.

neuralop.models.FNO breaks that assumption: the spectral-conv weights are
genuine complex64 (or complex128, if the model is cast to double) nn.Parameter
tensors, everything else (lifting, projection, channel-mixing MLP, biases)
is real. To keep treating "theta" as a single flat real vector -- which is
what the moment-propagation math (Sigma_theta = diag(sigma_theta^2), the
combined Jacobian J = [J_x  J_theta], etc.) assumes -- we split each complex
parameter into its real and imaginary parts and treat them as two independent
real scalars per element. This is NOT a hack: PyTorch's complex autograd
convention is specifically designed to make this valid. For a real-valued
scalar loss/output g and a complex parameter z = a + bi,

    torch.autograd.grad(g, z)  ==  dg/da + i * dg/db

(see "Autograd for Complex Numbers" in the PyTorch docs -- this is exactly
the convention that makes plain gradient descent `z -= lr * z.grad` work for
complex parameters). So `.real` and `.imag` of the returned grad tensor are
*exactly* the two real Jacobian columns we want for treating Re(z) and Im(z)
as independent real parameters -- no extra derivation or approximation
needed, just bookkeeping.

This matches the "Wirtinger convention" referenced in
fno_jacobian_covariance_context.md from the Kolmogorov-flow scoping work.
Whether it's safe to keep the resulting real-valued theta vector dense
throughout (no low-rank sketching) is a function of parameter count, not
something this module decides -- fine at Lorenz-96 scale (<100k params);
revisit for larger FNOs (see uq_jacobians.py's module docstring).

Scope note
----------
This module is dimension-agnostic -- it only ever looks at
model.named_parameters(), never at the model's input/output shape -- so it's
shared unchanged across every FNO system in this project (uqcore,
imported by both FNO_Lorenz96 and, eventually, FNO_Kolmogorov).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
from torch import Tensor


@dataclass
class ParamUnit:
    name: str
    shape: tuple
    is_complex: bool
    numel_real: int   # real scalars contributed: numel() if real, 2*numel() if complex
    offset: int        # start index of this unit within the flat real vector


@dataclass
class ParamLayout:
    units: List[ParamUnit] = field(default_factory=list)
    num_real_params: int = 0


def build_param_layout(model: torch.nn.Module) -> ParamLayout:
    """
    Walk model.named_parameters() once (in a fixed, stable order) and record
    shape / complex-ness / offset-into-flat-real-vector for each parameter
    tensor. Reuse the returned layout across flatten_params_real /
    assign_flat_real_params / Jacobian calls rather than rebuilding it every
    time -- it only depends on model architecture, not on parameter values.
    """
    units: List[ParamUnit] = []
    offset = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_complex = p.is_complex()
        n_real = p.numel() * (2 if is_complex else 1)
        units.append(ParamUnit(
            name=name,
            shape=tuple(p.shape),
            is_complex=is_complex,
            numel_real=n_real,
            offset=offset,
        ))
        offset += n_real
    return ParamLayout(units=units, num_real_params=offset)


def ordered_params(model: torch.nn.Module, layout: ParamLayout) -> List[torch.nn.Parameter]:
    """Return the nn.Parameter objects in the same order as layout.units."""
    named = dict(model.named_parameters())
    return [named[u.name] for u in layout.units]


def flatten_params_real(
    model: torch.nn.Module,
    layout: Optional[ParamLayout] = None,
) -> Tensor:
    """
    Flatten all trainable parameters into a single real-valued 1D tensor,
    splitting each complex parameter into [real_part_flat, imag_part_flat]
    (in that order, contiguous) at the position given by layout.

    Returns
    -------
    flat_real : (layout.num_real_params,)
    """
    if layout is None:
        layout = build_param_layout(model)
    named = dict(model.named_parameters())
    parts = []
    for unit in layout.units:
        p = named[unit.name].detach()
        if unit.is_complex:
            parts.append(p.real.reshape(-1))
            parts.append(p.imag.reshape(-1))
        else:
            parts.append(p.reshape(-1))
    return torch.cat(parts)


def assign_flat_real_params(
    model: torch.nn.Module,
    flat_real: Tensor,
    layout: Optional[ParamLayout] = None,
) -> None:
    """
    Inverse of flatten_params_real: write values from a flat real vector
    back into model's parameters in place (no_grad), reconstructing complex
    parameters from their (real, imag) halves.

    This is the FNO-aware analogue of assign_flat_params() in the MLP
    notebook (Cell 22), which only handled real parameters.
    """
    if layout is None:
        layout = build_param_layout(model)
    if flat_real.numel() != layout.num_real_params:
        raise ValueError(
            f"flat_real has {flat_real.numel()} entries, "
            f"layout expects {layout.num_real_params}"
        )
    named = dict(model.named_parameters())
    with torch.no_grad():
        for unit in layout.units:
            p = named[unit.name]
            if unit.is_complex:
                n = p.numel()
                real_part = flat_real[unit.offset:unit.offset + n].reshape(unit.shape)
                imag_part = flat_real[unit.offset + n:unit.offset + 2 * n].reshape(unit.shape)
                new_val = torch.complex(
                    real_part.to(dtype=torch.float64 if p.dtype == torch.complex128 else torch.float32),
                    imag_part.to(dtype=torch.float64 if p.dtype == torch.complex128 else torch.float32),
                ).to(dtype=p.dtype)
                p.copy_(new_val)
            else:
                n = p.numel()
                p.copy_(flat_real[unit.offset:unit.offset + n].reshape(unit.shape).to(dtype=p.dtype))


def clone_model_with_params(
    model: torch.nn.Module,
    flat_real: Tensor,
    layout: Optional[ParamLayout] = None,
) -> torch.nn.Module:
    """
    Deep-copy `model` and overwrite its parameters with `flat_real`.
    Used by the Monte Carlo baseline (Algorithm 2) to build S independently
    parameterized copies of the network, one per sampled theta_i.
    """
    import copy
    new_model = copy.deepcopy(model)
    assign_flat_real_params(new_model, flat_real, layout=layout)
    return new_model
