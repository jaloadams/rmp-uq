# owner: Janice Adams
"""
Shared style for the paper figures (Lorenz-63 and KS notebooks).

Matched to the figures of the earlier draft (Figs. 2-6 there): Computer Modern
text and math, full axis boxes, MC in blue, Algorithm 3 in orange, column
headers "(a)", "(b)" above the panels, one legend row under the figure, no
titles inside the figure (the caption carries that text).

Figures are drawn at their printed size, so a 9 pt label in the notebook is a
9 pt label in the paper (the old draft drew at 6-15 in and let LaTeX shrink
them, which is why fonts differed from figure to figure).

Use, in the setup cell of a paper-figure notebook:

    from uqcore import paper_style as ps
    ps.apply()
    fig, axs = plt.subplots(3, 2, figsize=ps.size(1.0, 0.55))   # full text width
    ...
    ps.column_headers(axs[0])          # (a), (b) above the top row
    ps.legend_below(fig, axs[0, 0])    # one row of legend entries under the figure

and in savefig(), before fig.savefig(...):

    ps.relabel(fig)                    # RMP -> Algorithm 3, trigger -> adaptive, M -> S, ...
"""

import re
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- sizes
TEXTWIDTH = 6.5          # in, text width of the draft (letter, 1 in margins)


def width(frac=1.0):
    """Figure width in inches for a fraction of the text width."""
    return TEXTWIDTH * frac


def size(frac=1.0, aspect=0.6):
    """(width, height) in inches; aspect = height / width."""
    w = width(frac)
    return (w, w * aspect)


# ---------------------------------------------------------------- rcParams
FONT_PT = 9              # axis labels, legend, column headers
TICK_PT = 8


def apply(usetex=False):
    """Set the paper style. usetex=True needs a LaTeX install on the machine running the notebook."""
    rc = {
        # Computer Modern, as in the old draft's figures, without needing LaTeX
        # (cmr10 has no Greek or unicode minus; DejaVu Serif fills any missing glyph, e.g. a unicode tau)
        "font.family": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,   # tick labels through mathtext (cmr10 has no unicode minus)
        "axes.unicode_minus": False,
        "font.size": FONT_PT,
        "axes.labelsize": FONT_PT,
        "axes.titlesize": FONT_PT,
        "figure.titlesize": FONT_PT + 1,
        "legend.fontsize": TICK_PT,
        "legend.title_fontsize": TICK_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        # thin lines, full boxes
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "grid.linewidth": 0.4, "grid.alpha": 0.4,
        "axes.labelpad": 2.0,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.columnspacing": 1.2,
        # saving
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,            # embed TrueType, so the PDF text stays editable/searchable
        "figure.dpi": 130,             # notebook display only
        "figure.constrained_layout.use": False,
    }
    if usetex and shutil.which("latex"):
        rc.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                   "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}"})
    elif usetex:
        print("paper_style: no latex found, using mathtext")
    mpl.rcParams.update(rc)


# ---------------------------------------------------------------- methods
# One entry per method; every paper figure takes colour / line style from here.
MC_COLOR = "tab:blue"          # MC samples, histograms, MC reference bands
MC_LINE = "black"              # MC reference / noise-floor lines in metric plots
ALG3_COLOR = "tab:orange"      # Algorithm 3, fixed tau
ADAPT_COLOR = "tab:orange"     # Algorithm 3, adaptive schedule (dashed, so it shares the orange)
ALG1_COLOR = "tab:red"         # Algorithm 1, single Gaussian
ORACLE_COLOR = "tab:purple"    # Gaussian oracle
MCN_COLOR = "tab:green"        # MC with N = S samples (noise floor)

STYLE = {
    "MC":          dict(color=MC_LINE, ls="-", lw=1.0),
    "MC samples":  dict(color=MC_COLOR, ls="-", lw=0.4, alpha=0.35),
    "Algorithm 3": dict(color=ALG3_COLOR, ls="-", lw=1.2),
    "adaptive":    dict(color=ADAPT_COLOR, ls=(0, (4, 2)), lw=1.2),
    "Algorithm 1": dict(color=ALG1_COLOR, ls="-", lw=1.0),
    "Gaussian oracle": dict(color=ORACLE_COLOR, ls="-.", lw=1.0),
    "MC, N = S":   dict(color=MCN_COLOR, ls=":", lw=1.0),
}
BAND_ALPHA = {1: 0.35, 2: 0.15}        # +-1 sigma, +-2 sigma fills (as in the old draft)
TAU_CMAP = "viridis"                   # several fixed tau on one axis
HEAT_CMAP = "turbo"                    # KS mean / std maps (the old draft's jet look)
DIFF_CMAP = "Blues"                    # KS |difference| maps


def style(method, **override):
    """Keyword arguments for ax.plot for a method name in STYLE."""
    kw = dict(STYLE[method])
    kw.update(override)
    return kw


def tau_colors(taus):
    """One colour per fixed tau, in order, from TAU_CMAP."""
    cmap = plt.get_cmap(TAU_CMAP)
    n = max(len(taus) - 1, 1)
    return {t: cmap(0.9 * i / n) for i, t in enumerate(taus)}


# ---------------------------------------------------------------- layout helpers
def column_headers(axes, labels="abcdefgh", pad=4):
    """'(a)', '(b)', ... centred above each axis of the top row, like the old draft."""
    for ax, l in zip(list(axes), labels):
        ax.set_title(f"({l})", fontsize=FONT_PT, pad=pad)


def row_labels(axes, labels, x=-0.28):
    """Bold-free row labels left of the y labels (e.g. 'Mean', 'Standard deviation')."""
    for ax, l in zip(list(axes), labels):
        ax.text(x, 0.5, l, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=FONT_PT)


def legend_below(fig, source=None, ncol=None, y=0.0, handles=None, labels=None, **kw):
    """One centred legend row under the figure. source: an axis (or list of axes) to take entries from."""
    if handles is None:
        handles, labels, seen = [], [], set()
        for ax in (source if isinstance(source, (list, tuple)) else [source]):
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in seen and not l.startswith("_"):
                    seen.add(l); handles.append(h); labels.append(l)
        for ax in fig.axes:                          # drop per-axis legends, the figure legend replaces them
            if ax.get_legend() is not None:
                ax.get_legend().remove()
    return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y),
                      ncol=ncol or len(handles), frameon=False, **kw)


# ---------------------------------------------------------------- names
# Notebook vocabulary -> paper vocabulary. Applied to every text in a figure by relabel().
# Order matters: longer / more specific patterns first.
RENAMES = [
    (r"\bRMP\b|\bRMS\b|\bAlg\.? ?3\b|\balg3\b", "Algorithm 3"),
    (r"\bAlg\.? ?1\b|\balg1\b", "Algorithm 1"),
    (r"\bAlg\.? ?2\b|\balg2\b", "Algorithm 2"),
    (r"\blinear trigger\b|\btrigger\b", "adaptive"),
    (r"\bTrigger\b", "Adaptive"),
    (r" ?\(E[1-4]\)", ""),                      # experiment tags (E1-E4) are notebook-only
    (r"\bKS short\b", "Short window"), (r"\bKS long\b", "Long window"),
    (r"\bx0 ?= ?colab\b", "Main"),
    (r"\bcolab\b", "main"),
    (r"\bx0 ?= ?(\w+)", r"\1"),
    (r"(?<![\w$\\])M ?= ?", "$S$ = "),          # M = 100 -> S = 100
    (r"(?<![\w$\\])N_eq\b", r"$N_{\\mathrm{eq}}$"),
    (r"(?<![\w$\\])tau(?![\w])", r"$\\tau$"),
    (r"τ", r"$\\tau$"),
    (r"ε", r"$\\varepsilon$"),
    (r"σ", r"$\\sigma$"),
    (r"θ", r"$\\theta$"),
    (r"(?<![\w$\\])W2\b", "$W_2$"),
]


def _rename(s):
    if not s or "$" in s and s.count("$") % 2:
        return s
    out = s
    for pat, rep in RENAMES:
        # skip replacements inside existing math ($...$)
        parts = re.split(r"(\$[^$]*\$)", out)
        out = "".join(p if p.startswith("$") else re.sub(pat, rep, p) for p in parts)
    return out.replace("$ $", " ")


def relabel(fig):
    """Rewrite notebook names in every title, label, legend entry and annotation of fig (not tick labels)."""
    texts = []
    for ax in fig.axes:
        texts += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        texts += [t for t in ax.texts]
        if ax.get_legend() is not None:
            texts += list(ax.get_legend().get_texts()) + [ax.get_legend().get_title()]
    for lg in fig.legends:
        texts += list(lg.get_texts()) + [lg.get_title()]
    texts += list(fig.texts)
    for sf in getattr(fig, "subfigs", []):
        texts += list(sf.texts)
        if getattr(sf, "_suptitle", None) is not None:
            texts.append(sf._suptitle)
    for t in texts:
        if t is not None:
            t.set_text(_rename(t.get_text()))
    return fig


# ---------------------------------------------------------------- time series in the style of the earlier draft
# (Figs. 2, 4, 5 there): the same colours in every column, whatever the method -- orange mean, blue +-1 sigma band,
# orange +-2 sigma band, blue MC sample paths on top -- and one legend "MC Samples / Predicted Mean / +-1 sigma / +-2 sigma".
UQ_SAMPLE = dict(color="tab:blue", lw=0.4, alpha=0.35)
UQ_MEAN = dict(color="tab:orange", lw=1.4)
UQ_BAND = {1: dict(color="tab:blue", alpha=0.35), 2: dict(color="tab:orange", alpha=0.3)}


def uq_panel(ax, ts_samples, samples, ts_mean, mu, sd):
    """One panel: +-2 sigma (orange), +-1 sigma (blue), the MC sample paths, then the mean (orange)."""
    ax.fill_between(ts_mean, mu - 2 * sd, mu + 2 * sd, lw=0, **UQ_BAND[2])
    ax.fill_between(ts_mean, mu - sd, mu + sd, lw=0, **UQ_BAND[1])
    ax.plot(ts_samples, samples, rasterized=True, **UQ_SAMPLE)
    ax.plot(ts_mean, mu, **UQ_MEAN)


def uq_legend(fig, y=0.02):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color="tab:blue", lw=0.8, alpha=0.6), Line2D([], [], **UQ_MEAN),
         Patch(lw=0, **UQ_BAND[1]), Patch(lw=0, **UQ_BAND[2])]
    return legend_below(fig, handles=h, labels=["MC Samples", "Predicted Mean", r"$\pm1\sigma$", r"$\pm2\sigma$"], y=y)


# ---------------------------------------------------------------- log axes with enough labelled ticks
def log_ticks(ax, axis="y", min_ticks=3):
    """Label at least min_ticks ticks on a log axis. Spans of >= min_ticks decades keep the 10^k labels;
    shorter spans get 1-3 or 1-2-5 ticks per decade, labelled as plain numbers (0.2, 0.5, 1, 3, ...)."""
    import math
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    lo, hi = min(lo, hi), max(lo, hi)
    for subs in [(1.0,), (1.0, 3.0), (1.0, 2.0, 5.0), (1.0, 2.0, 3.0, 5.0, 7.0)]:
        ticks = sorted(m * 10.0 ** k for k in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
                       for m in subs if lo <= m * 10.0 ** k <= hi)
        if len(ticks) >= min_ticks:
            break
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_formatter(NullFormatter())
    if subs == (1.0,):
        a.set_major_formatter(FuncFormatter(lambda v, _: rf"$10^{{{int(round(math.log10(v)))}}}$"))
    else:
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
    return ticks
