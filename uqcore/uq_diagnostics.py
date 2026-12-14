# owner: Janice Adams
"""
Per-step diagnostics for Algorithm 3 (used by uq_propagation.linearized_rollout when
extra_diagnostics=True or linearization_check_every > 0).

activation_flip_fraction: how often the Leaky ReLU activation pattern changes between the
linearization point (x^i, theta_bar) and perturbed points (x^i + dx, theta_bar + dtheta), with
dx ~ N(0, Sigma^i) and dtheta ~ N(0, diag(sigma_theta^2)). While the pattern is unchanged, the
network is exactly affine in x (and the first-order expansion in (x, theta) misses only the
bilinear dW * dW terms); flips mark where the linearization starts to break down. It is a
candidate trigger signal for adaptive resampling.

Supports MLPs built by uqcore.mlp (an nn.Sequential `net` of Linear / LeakyReLU layers), wrapped
in RegressionModule (optional input normalization). Returns None for other architectures.
"""

from typing import Optional

import torch
from torch import Tensor, nn


def _mlp_layers(model):
    """[(weight_name, bias_name or None, negative_slope or None)] in forward order, or None."""
    inner = getattr(model, "model", model)
    net = getattr(inner, "net", None)
    if not isinstance(net, nn.Sequential):
        return None
    prefix = "model.net." if hasattr(model, "model") else "net."
    layers, mods = [], list(net.named_children())
    for i, (name, mod) in enumerate(mods):
        if isinstance(mod, nn.Linear):
            slope = None
            if i + 1 < len(mods) and isinstance(mods[i + 1][1], nn.LeakyReLU):
                slope = mods[i + 1][1].negative_slope
            elif i + 1 < len(mods):
                return None                      # unsupported layer after a Linear
            layers.append((prefix + name + ".weight",
                           prefix + name + ".bias" if mod.bias is not None else None, slope))
        elif not isinstance(mod, nn.LeakyReLU):
            return None
    return layers


@torch.no_grad()
def activation_flip_fraction(
    model: nn.Module,
    layout,
    particles: Tensor,                 # (M, d) linearization points
    Sigma_x: Optional[Tensor],         # (M, d, d) local covariances (None: no state perturbation)
    sigma_theta: Tensor,               # (p,)
    theta_mean: Tensor,                # (p,) flat parameters (theta_bar)
    n_draws: int = 8,
    generator: Optional[torch.Generator] = None,
):
    """
    Returns dict(flip_frac_mean, flip_frac_max) over particles (fraction of hidden units whose
    pre-activation sign differs from the linearization point, averaged over n_draws draws), or
    None if the model isn't a supported MLP. The n_draws parameter draws are shared by all particles.
    """
    layers = _mlp_layers(model)
    if layers is None:
        return None
    M, d = particles.shape
    dtype = particles.dtype
    units = {u.name: u for u in layout.units}

    def unflat(theta):            # (K, p) -> {name: (K, *shape)}
        return {n: theta[:, u.offset:u.offset + u.numel_real].reshape(theta.shape[0], *u.shape)
                for n, u in units.items()}

    z = torch.randn(n_draws, theta_mean.numel(), generator=generator, dtype=dtype)
    p_base = unflat(theta_mean.reshape(1, -1))
    p_pert = unflat(theta_mean.reshape(1, -1) + sigma_theta.reshape(1, -1).to(dtype) * z)

    x = particles
    if Sigma_x is not None:
        S = 0.5 * (Sigma_x + Sigma_x.transpose(-1, -2))
        evals, evecs = torch.linalg.eigh(S)
        L = (evecs * evals.clamp_min(0).sqrt().unsqueeze(-2)) @ evecs.transpose(-1, -2)
        eps = torch.randn(n_draws, M, d, generator=generator, dtype=dtype)
        xp = x.unsqueeze(0) + torch.einsum("mij,kmj->kmi", L, eps)          # (K, M, d)
    else:
        xp = x.unsqueeze(0).expand(n_draws, M, d)

    mean = getattr(model, "input_mean", None)
    std = getattr(model, "input_std", None)
    if mean is not None:
        x, xp = (x - mean) / std, (xp - mean) / std

    h0, h = x, xp
    flips, total = torch.zeros(M, dtype=dtype), 0
    for w_name, b_name, slope in layers:
        W0, Wk = p_base[w_name][0], p_pert[w_name]                        # (o, i), (K, o, i)
        a0 = h0 @ W0.T + (p_base[b_name][0] if b_name else 0)              # (M, o)
        ak = torch.einsum("kmi,koi->kmo", h, Wk) + (p_pert[b_name].unsqueeze(1) if b_name else 0)
        if slope is None:                                                  # output layer
            break
        flips += ((a0.unsqueeze(0) > 0) != (ak > 0)).to(dtype).mean(dim=0).sum(dim=-1)
        total += a0.shape[-1]
        h0 = torch.where(a0 > 0, a0, slope * a0)
        h = torch.where(ak > 0, ak, slope * ak)
    frac = flips / max(total, 1)
    return dict(flip_frac_mean=frac.mean().item(), flip_frac_max=frac.max().item())
