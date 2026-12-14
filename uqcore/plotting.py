# owner: Janice Adams
"""
Plotting helpers shared across systems.

Moved here from systems/lorenz96/sys_utils/plotter_utils.py and
systems/kolmogorov/sys_utils/plotter_utils.py, where plot_training_metrics and
_normalize_result were identical copies and plot_uq_timeseries differed only
in its row labels. Each system's plotter_utils.py imports these and keeps a
thin plot_uq_timeseries wrapper with its own labels (node vs pixel), plus its
system-specific plots and rcParams style.

  plot_training_metrics   loss curves from Lightning's CSVLogger
  plot_uq_timeseries      per-coordinate mean +/- k sigma, one column per method
  plot_uq_heatmaps        space-time (Hovmoller) mean/std heatmaps, MC vs one
                          method, for 1D-field states (Lorenz-96, KS)
  plot_uq_corner          joint/marginal sample clouds at one time, MC vs one method
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

var_alphas = {1.0: 0.35, 2.0: 0.15}


def plot_training_metrics(save_dir="lightning_logs", metrics=("train_loss", "val_loss"), verbose=False):
    """
    Plot logged metrics vs. epoch from Lightning's default CSVLogger output.

    Grabs the latest version_*/ subfolder, takes each epoch's last logged
    value, plots on a log y-axis.

    Args:
        save_dir: directory containing version_*/ subfolders (Lightning's
            default is "lightning_logs" relative to wherever the Trainer runs)
        metrics: iterable of column names in metrics.csv to plot (e.g.
            ("train_loss", "val_loss"))
        verbose: if True, print summary stats / head / tail of the raw log

    Returns:
        the created Figure
    """
    # plain string sort puts "version_10" before "version_9" (lexicographic,
    # not numeric) -- sort by the actual integer instead so this always finds
    # the true latest run once you hit double-digit version numbers.
    versions = [v for v in os.listdir(save_dir) if v.startswith("version_")]
    latest_version = sorted(versions, key=lambda v: int(v.split("_")[1]))[-1]
    metrics_path = os.path.join(save_dir, latest_version, "metrics.csv")

    df = pd.read_csv(metrics_path)
    if verbose:
        print("Summary:")
        print(df.describe())
        print("First rows:")
        print(df.head())
        print("Last rows:")
        print(df.tail())

    # multiple rows can be logged per epoch (train vs val vs test steps) --
    # take the last non-null value logged for each epoch
    epoch_last = df.groupby("epoch").last().reset_index()

    plot_metric = {}
    for m in metrics:
        if m not in epoch_last.columns:
            print(f"{m!r} not in logged metrics; available: {epoch_last.columns.tolist()}")
            continue
        plot_metric[m] = epoch_last[m]

    fig, axes = plt.subplots(ncols=len(plot_metric), figsize=(5 * len(plot_metric), 4))
    axes = [axes] if len(plot_metric) == 1 else list(axes)
    for ax, (m, series) in zip(axes, plot_metric.items()):
        ax.plot(epoch_last["epoch"], series, linestyle="-")
        ax.set_title(m)
        ax.set_xlabel("epoch")
        ax.set_ylabel(m)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def _normalize_result(entry):
    """
    results entries accept (label, mu, std, color), (label, mu, std, color,
    samples), or (label, mu, std, color, samples, sample_color). `samples` is
    an optional (T, n_samples, len(indices)) array of that method's own
    per-particle trajectories (e.g. Algorithm 3's samples_hist from
    finalize_rollout_state), already sliced to the same index subset as mu/std.
    `sample_color` lets the sample cloud be drawn in a different (typically
    lighter/duller) color than the mean line + shaded bands, so the two don't
    blend together when they'd otherwise share `color` -- defaults to `color`
    if omitted. Missing/omitted samples normalizes to (None, None).
    """
    if len(entry) == 6:
        return entry
    if len(entry) == 5:
        label, mu, std, color, samples = entry
        return label, mu, std, color, samples, None
    if len(entry) == 4:
        label, mu, std, color = entry
        return label, mu, std, color, None, None
    raise ValueError(
        f"results entries must be (label, mu, std, color), "
        f"(label, mu, std, color, samples), or "
        f"(label, mu, std, color, samples, sample_color), got {len(entry)} elements"
    )


def plot_uq_timeseries(
    ts,                          # (T,)
    indices,                     # list/tuple of state indices being plotted -- labeling only
    results,                     # list of (label, mu, std, color[, samples]) -- see _normalize_result
    max_samples_to_plot=100,
    shade_sigmas=(1.0, 2.0),
    sys_name="",
    figsize=None,
    save_fig=False,
    fig_name=None,
    row_label=lambda i: rf"$x_{{{i}}}(t)$",
    index_name="nodes",
):
    """
    Grid of subplots: one row per selected state index, one column per entry
    in `results` (in the order passed in -- e.g. results=[MC, Alg3] gives MC
    on the left, Alg3 on the right). Each column overlays its method's mean
    line + shaded +/-k*sigma bands (k in shade_sigmas, lighter shade for the
    wider band) in that method's own color.

    Each `results` entry can carry its own per-particle samples as an
    optional 5th tuple element, drawn only in that method's own column, in
    sample_color if given (6th element) or the method's color otherwise.

    Args:
        ts: (T,) time values
        indices: state indices being plotted, for row labels only (arrays
            passed in must already be sliced to just these indices, in the
            same order)
        results: list of (label, mu, std, color), (label, mu, std, color, samples), or
            (label, mu, std, color, samples, sample_color) tuples, each (T, len(indices))
            (samples: (T, n_samples, len(indices)))
        shade_sigmas: which k*sigma bands to shade (paired with var_alphas)
        save_fig / fig_name: save the figure to fig_name if True
        row_label: function index -> y-axis label for that row
        index_name: word used in the title ("nodes", "pixels", "components", ...)

    Returns:
        (fig, axs) -- axs shape (len(indices), len(results))
    """
    n_rows = len(indices)
    n_methods = len(results)
    if n_methods == 0:
        raise ValueError("results must contain at least one (label, mu, std, color) entry.")

    if figsize is None:
        figsize = (4.5 * n_methods, 2.5 * n_rows)

    fig, axs = plt.subplots(n_rows, n_methods, sharex=True, sharey="row",
                             figsize=figsize, squeeze=False)

    for col, entry in enumerate(results):
        label, mu, std, color, samples, sample_color = _normalize_result(entry)
        if sample_color is None:
            sample_color = color
        for row, idx in enumerate(indices):
            ax = axs[row, col]

            if samples is not None:
                own_samp = samples[:, :max_samples_to_plot, row]
                ax.plot(ts, own_samp, color=sample_color, linewidth=0.5, alpha=0.25)
                ax.plot([], [], color=sample_color, linewidth=0.5, alpha=0.25,
                        label=f"{own_samp.shape[1]} {label} samples")

            ax.plot(ts, mu[:, row], color=color, label=label)
            for k in sorted(shade_sigmas):
                alpha = var_alphas.get(k, 0.2)
                ax.fill_between(
                    ts, mu[:, row] - k * std[:, row], mu[:, row] + k * std[:, row],
                    color=color, alpha=alpha, linewidth=0,
                    label=rf"{label} $\pm{k:g}\sigma$",
                )

            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(row_label(idx))
            if row == n_rows - 1:
                ax.set_xlabel("t")

    handles, labels = [], []
    for row in range(n_rows):
        for col in range(n_methods):
            h, l = axs[row, col].get_legend_handles_labels()
            handles += h
            labels += l
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), ncol=min(len(by_label), 4),
               loc="outside lower center", bbox_to_anchor=(0.5, -0.05), frameon=False)
    fig.suptitle(f"{sys_name} UQ comparison, {index_name} {list(indices)}".strip())
    plt.tight_layout()

    if save_fig:
        if not fig_name:
            print("Trying to save fig but fig_name is blank!")
        else:
            fig.savefig(fig_name, bbox_inches="tight")

    return fig, axs


def _uq_heatmap_row(axes_row, field_mc, field_other, Tgrid, Ngrid,
                     cmap="turbo", cmap_diff="Blues",
                     label_mc="MC", label_other="Method",
                     row_idx=0, nrows=1, space_label="node"):
    """Fill a row of 3 axes: [MC, other method, |difference|]. Returns pcms
    for colorbar creation by the caller."""
    vmin = min(field_mc.min(), field_other.min())
    vmax = max(field_mc.max(), field_other.max())

    diff_field = abs(field_mc - field_other)
    vmax_diff = diff_field.max() if diff_field.size else 1.0

    fields = [
        (field_mc, cmap, vmin, vmax, label_mc),
        (field_other, cmap, vmin, vmax, label_other),
        (diff_field, cmap_diff, 0, vmax_diff, "Difference"),
    ]

    pcms = []
    for col_idx, (ax, (field, cm, vmin_, vmax_, col_label)) in enumerate(zip(axes_row, fields)):
        pcm = ax.pcolormesh(Tgrid, Ngrid, field, cmap=cm, vmin=vmin_, vmax=vmax_, shading="auto")
        ax.set_title(col_label, fontsize=11)
        ax.set_ylabel(space_label) if col_idx == 0 else ax.set_ylabel("")
        ax.set_xlabel("t") if row_idx == nrows - 1 else ax.set_xlabel("")
        pcms.append(pcm)

    return pcms


def plot_uq_heatmaps(
    mu_mc, Sigma_mc,
    mu_other, Sigma_other,
    ts, node_indices=None,
    mode="both",
    label_other="Alg. 3 (Resampled Moment Prop.)",
    title=None,
    cmap="turbo",
    cmap_diff="Blues",
    save_fig=False,
    fig_name=None,
    space_coords=None,
    space_label="node",
):
    """
    Space-time (Hovmoller-style) heatmap comparison for a 1D-field state:
    mean and/or std, MC vs one other method, plus |difference|, over all (or
    a chosen subset of) state indices.

    Args:
        mu_mc, Sigma_mc: (T, N), (T, N, N) Monte Carlo mean/covariance history
        mu_other, Sigma_other: (T, N), (T, N, N) comparison method's mean/covariance history
        ts: (T,) time values
        node_indices: which state indices to include (default: all N, in order)
        mode: "mean", "std", or "both"
        label_other: column label for the comparison method
        space_coords: optional (N,) physical coordinate of each state index
            (e.g. KS grid points y); default uses the index itself
        space_label: y-axis label ("node" for Lorenz-96, "y" for KS)

    Returns:
        (fig, axes)
    """
    def to_numpy(t):
        return t.detach().cpu().numpy() if hasattr(t, "detach") else t

    def extract_std(Sigma):
        Sigma = to_numpy(Sigma)
        return Sigma.diagonal(axis1=-2, axis2=-1) ** 0.5

    mu_mc, mu_other = to_numpy(mu_mc), to_numpy(mu_other)
    std_mc, std_other = extract_std(Sigma_mc), extract_std(Sigma_other)
    ts = to_numpy(ts)

    N = mu_mc.shape[1]
    if node_indices is None:
        node_indices = list(range(N))
    node_indices = list(node_indices)

    mu_mc, mu_other = mu_mc[:, node_indices], mu_other[:, node_indices]
    std_mc, std_other = std_mc[:, node_indices], std_other[:, node_indices]

    space = node_indices if space_coords is None else np.asarray(to_numpy(space_coords))[node_indices]
    Tgrid, Ngrid = np.meshgrid(ts, space, indexing="ij")

    if mode == "mean":
        nrows, datasets = 1, [("Mean", mu_mc, mu_other, r"$\mu$")]
    elif mode == "std":
        nrows, datasets = 1, [("Std Dev", std_mc, std_other, r"$\sigma$")]
    elif mode == "both":
        nrows, datasets = 2, [("Mean", mu_mc, mu_other, r"$\mu$"),
                               ("Std Dev", std_mc, std_other, r"$\sigma$")]
    else:
        raise ValueError("mode must be 'mean', 'std', or 'both'")

    fig, axes = plt.subplots(nrows, 3, figsize=(15, 4.5 * nrows),
                              sharex=True, sharey=True, constrained_layout=True, squeeze=False)

    if title is not None:
        fig.suptitle(title)

    for row_idx, (row_label, field_mc, field_other, clabel) in enumerate(datasets):
        row_axes = axes[row_idx, :]
        pcms = _uq_heatmap_row(
            row_axes, field_mc, field_other, Tgrid, Ngrid,
            cmap=cmap, cmap_diff=cmap_diff,
            label_mc="MC", label_other=label_other,
            row_idx=row_idx, nrows=nrows, space_label=space_label,
        )
        diff_label = rf"$|\Delta {clabel.strip('$')}|$"
        cb_main = fig.colorbar(pcms[0], ax=row_axes[0:2])
        cb_main.ax.set_title(clabel, pad=6)
        cb_diff = fig.colorbar(pcms[2], ax=row_axes[2])
        cb_diff.ax.set_title(diff_label, pad=6)

    if save_fig:
        if not fig_name:
            print("Trying to save fig but fig_name is blank!")
        else:
            fig.savefig(fig_name, bbox_inches="tight")

    return fig, axes


def plot_uq_corner(
    results,                     # exactly 2 entries of (label, mu, std, color, samples[, sample_color])
    indices,                     # state indices the samples' last axis corresponds to -- labeling only
    t_index,                     # timestep to plot
    ts=None,                     # optional (T,) time values, for the title
    max_samples_to_plot=100,
    labels=None,                 # optional axis labels, one per index (default "x_{i}")
    bins=20,
    scatter_color="black",
    marker_size=2.0,
    panel_letters=("(a)", "(b)"),
    show_method_labels=True,
    sys_name="",
    title=None,                  # None: auto "{sys_name}, t = ..."; "" for no title
    panel_size=1.6,
    save_fig=False,
    fig_name=None,
):
    """
    Two side-by-side corner plots at timestep t_index: panel (a) for
    results[0] (usually MC), panel (b) for results[1] (a propagated method).
    Within each panel, below-diagonal cells scatter one coordinate's samples
    against another's, and diagonal cells show that coordinate's marginal as a
    histogram normalized to probability per bin (so ensembles with different
    sample counts are directly comparable). Only sample clouds are drawn, as in
    the MLP paper's Lorenz joint/marginal figure.

    Moved here from systems/kolmogorov/sys_utils/plotter_utils.py (which keeps
    a wrapper with its pixel labels) so Lorenz-63 can use it too.

    Axis limits and histogram bins are shared across both panels, per
    coordinate, so the two clouds can be compared position-for-position.

    Args:
        results: list of exactly two entries in plot_uq_timeseries's format
            (see _normalize_result); each entry must include `samples`, shape
            (T, n, len(indices)). mu/std are not used here.
        indices: state indices, in the same order as the samples' last axis
            (labeling only).
        t_index: timestep to plot.
        max_samples_to_plot: first n samples/particles used from each entry.
        labels: axis label per index; defaults to "x_{i}".
        bins: number of histogram bins (shared edges across both panels).

    Note on Alg. 3 particles: between resampling steps, Alg. 3's stored
    particles are the propagated local *means*; the local covariances aren't
    in the point cloud. Only at a resampling step (t a multiple of
    resample_every) are the particles actual draws from the mixture, which is
    the like-for-like comparison against MC samples (the MLP paper's figure is
    at t = 400 steps with a resampling interval of 20, i.e. a resampling step).

    Returns:
        fig
    """
    if len(results) != 2:
        raise ValueError(f"plot_uq_corner takes exactly 2 results entries, got {len(results)}.")

    k = len(indices)
    if k < 2:
        raise ValueError("need at least 2 coordinates for a corner plot.")
    if labels is None:
        labels = [rf"$x_{{{i}}}$" for i in indices]

    clouds, hist_colors, method_labels = [], [], []
    for entry in results:
        label, _, _, color, samples, sample_color = _normalize_result(entry)
        if samples is None:
            raise ValueError(f"results entry {label!r} has no samples; plot_uq_corner needs them.")
        s = samples.detach().cpu().numpy() if hasattr(samples, "detach") else np.asarray(samples)
        if t_index >= s.shape[0]:
            raise ValueError(f"t_index={t_index} but {label!r} only has T={s.shape[0]} steps.")
        if s.shape[-1] != k:
            raise ValueError(f"{label!r} samples have {s.shape[-1]} coordinates, but {k} indices were given.")
        clouds.append(s[t_index, :max_samples_to_plot, :])          # (n, k)
        hist_colors.append(sample_color if sample_color is not None else color)
        method_labels.append(label)

    # Shared limits / bin edges per coordinate across both panels.
    allv = np.concatenate(clouds, axis=0)
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    lims = list(zip(lo - 0.05 * span, hi + 0.05 * span))
    edges = [np.linspace(lims[j][0], lims[j][1], bins + 1) for j in range(k)]
    hmax = [max(np.histogram(c[:, j], bins=edges[j])[0].max() / c.shape[0] for c in clouds)
            for j in range(k)]

    fig = plt.figure(figsize=(2 * k * panel_size + 1.0, k * panel_size + 0.9), layout="constrained")
    subfigs = fig.subfigures(1, 2, wspace=0.06)

    for sf, cloud, hc, lab, letter in zip(subfigs, clouds, hist_colors, method_labels, panel_letters):
        n = cloud.shape[0]
        sf.suptitle(f"{letter} {lab}" if show_method_labels else letter, fontsize=12)
        axs = sf.subplots(k, k, squeeze=False)
        for r in range(k):
            for c in range(k):
                ax = axs[r, c]
                if c > r:
                    ax.set_visible(False)
                    continue
                if r == c:
                    ax.hist(cloud[:, c], bins=edges[c], weights=np.full(n, 1.0 / n),
                            color=hc, alpha=0.7)
                    ax.set_ylim(0, 1.1 * hmax[c])
                else:
                    ax.scatter(cloud[:, c], cloud[:, r], s=marker_size, color=scatter_color,
                               linewidths=0, rasterized=True)
                    ax.set_ylim(lims[r])
                ax.set_xlim(lims[c])
                ax.tick_params(labelsize=8)
                if r == k - 1:
                    ax.set_xlabel(labels[c])
                if c == 0:
                    ax.set_ylabel(labels[r])

    if title is None:
        tstr = f"t = {ts[t_index]:g}" if ts is not None else f"step {t_index}"
        title = f"{sys_name}, {tstr}" if sys_name else tstr
    if title:
        fig.suptitle(title)

    if save_fig:
        if not fig_name:
            print("Trying to save fig but fig_name is blank!")
        else:
            fig.savefig(fig_name, bbox_inches="tight", dpi=300)

    return fig
