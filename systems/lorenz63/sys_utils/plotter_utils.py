# owner: Janice Adams
"""
Lorenz-63 plots, plus uqcore's shared plots with x/y/z labels.
"""

import numpy as np
import matplotlib.pyplot as plt

from uqcore.plotting import plot_training_metrics, _normalize_result, var_alphas  # noqa: F401
from uqcore import plotting as _core_plotting

plt.rcParams.update({
    "figure.figsize": (9, 4),
    "figure.titlesize": 16,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
})

gt_color = "black"
pred_color = "tab:orange"
COORD_LABELS = ("$X$", "$Y$", "$Z$")


def plot_lorenz63(ts, sol, title="", axs=None, color=gt_color, label=None):
    """Three stacked panels X(t), Y(t), Z(t). sol: [T, 3]."""
    sol = np.asarray(sol)
    if axs is None:
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 6))
    else:
        fig = axs[0].figure
    for i, ax in enumerate(axs):
        ax.plot(ts, sol[:, i], color=color, label=label)
        ax.set_ylabel(COORD_LABELS[i])
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("t")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axs


def plot_attractor(sol, title="", ax=None, color=gt_color, linewidth=0.4):
    """3D phase-space plot of one or more trajectories. sol: [T, 3] or [n, T, 3]."""
    sol = np.asarray(sol)
    sols = sol[None] if sol.ndim == 2 else sol
    if ax is None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(projection="3d")
    for s in sols:
        ax.plot(s[:, 0], s[:, 1], s[:, 2], color=color, linewidth=linewidth)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    if title:
        ax.set_title(title)
    return ax


def plot_rollout_comparison(ts, true_sol, pred_sol, title="Rollout vs. true"):
    """True vs. model rollout, three stacked panels."""
    fig, axs = plot_lorenz63(ts, true_sol, color=gt_color, label="true")
    plot_lorenz63(ts, pred_sol, axs=axs, color=pred_color, label="model rollout")
    axs[0].legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    return fig, axs


def plot_uq_timeseries(ts, indices, results, max_samples_to_plot=100, shade_sigmas=(1.0, 2.0),
                       sys_name="Lorenz-63", figsize=None, save_fig=False, fig_name=None):
    """uqcore.plotting.plot_uq_timeseries with X/Y/Z row labels (indices into (X, Y, Z))."""
    return _core_plotting.plot_uq_timeseries(
        ts, indices, results, max_samples_to_plot=max_samples_to_plot,
        shade_sigmas=shade_sigmas, sys_name=sys_name, figsize=figsize,
        save_fig=save_fig, fig_name=fig_name,
        row_label=lambda i: ("$X(t)$", "$Y(t)$", "$Z(t)$")[i],
        index_name="components",
    )


def plot_uq_corner(results, t_index, ts=None, max_samples_to_plot=1000, sys_name="Lorenz-63", **kw):
    """uqcore.plotting.plot_uq_corner over (X, Y, Z) -- the paper's joint/marginal figure."""
    return _core_plotting.plot_uq_corner(
        results, [0, 1, 2], t_index, ts=ts, max_samples_to_plot=max_samples_to_plot,
        labels=list(COORD_LABELS), sys_name=sys_name, **kw)
