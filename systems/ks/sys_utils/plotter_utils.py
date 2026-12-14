# owner: Janice Adams
"""
KS plots (space-time fields), plus uqcore's shared plots with grid-point labels.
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


def plot_ks(ts, y, sol, title="", ax=None, cmap="RdBu_r", vmin=None, vmax=None):
    """Space-time heatmap u(y, t). sol: [T, N]."""
    sol = np.asarray(sol)
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 3.5))
    else:
        fig = ax.figure
    lim = np.abs(sol).max()
    pcm = ax.pcolormesh(ts, y, sol.T, cmap=cmap, shading="auto",
                        vmin=-lim if vmin is None else vmin, vmax=lim if vmax is None else vmax)
    fig.colorbar(pcm, ax=ax, label="u")
    ax.set_xlabel("t")
    ax.set_ylabel("y")
    if title:
        ax.set_title(title)
    return fig, ax


def plot_rollout_comparison(ts, y, true_sol, pred_sol, title="Rollout vs. true"):
    """True | model rollout | |difference|, as space-time heatmaps."""
    true_sol, pred_sol = np.asarray(true_sol), np.asarray(pred_sol)
    lim = max(np.abs(true_sol).max(), np.abs(pred_sol).max())
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(10, 9), constrained_layout=True)
    plot_ks(ts, y, true_sol, title="true", ax=axs[0], vmin=-lim, vmax=lim)
    plot_ks(ts, y, pred_sol, title="model rollout", ax=axs[1], vmin=-lim, vmax=lim)
    plot_ks(ts, y, np.abs(true_sol - pred_sol), title="|difference|", ax=axs[2],
            cmap="Blues", vmin=0, vmax=None)
    fig.suptitle(title)
    return fig, axs


def plot_uq_timeseries(ts, indices, results, y=None, max_samples_to_plot=100,
                       shade_sigmas=(1.0, 2.0), sys_name="Kuramoto-Sivashinsky", figsize=None,
                       save_fig=False, fig_name=None):
    """uqcore.plotting.plot_uq_timeseries with grid-point labels (u at y = y[i] if y is given)."""
    if y is None:
        row_label = lambda i: f"$u_{{{i}}}(t)$"          # noqa: E731
    else:
        row_label = lambda i: f"$u(y={y[i]:.1f}, t)$"   # noqa: E731
    return _core_plotting.plot_uq_timeseries(
        ts, indices, results, max_samples_to_plot=max_samples_to_plot,
        shade_sigmas=shade_sigmas, sys_name=sys_name, figsize=figsize,
        save_fig=save_fig, fig_name=fig_name, row_label=row_label, index_name="grid points",
    )


def plot_uq_heatmaps(mu_mc, Sigma_mc, mu_other, Sigma_other, ts, y=None, **kw):
    """uqcore.plotting.plot_uq_heatmaps on the physical grid y (the paper's KS heatmap figure)."""
    return _core_plotting.plot_uq_heatmaps(
        mu_mc, Sigma_mc, mu_other, Sigma_other, ts,
        space_coords=y, space_label="y" if y is not None else "grid point", **kw)
