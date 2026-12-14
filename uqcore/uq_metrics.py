# owner: Janice Adams
"""
Metrics comparing a predicted state distribution with a Monte Carlo reference, one time step at a
time (plan: claude/lorenz63-uq-metrics-summary.md in the project).

A prediction at one time is one of
    Mixture(means (M, d), covs (M, d, d) or None)   Algorithm 3 (covs None = point cloud)
    Gaussian(mean (d,), cov (d, d))                 Algorithm 1, or the Gaussian oracle
    Samples(x (N, d))                               Monte Carlo with N samples
and the reference is a sample array (N_ref, d), with its moments usually precomputed from all
samples (reference_moments).

Metrics (moments use exact mixture / Gaussian moments; the rest use samples or marginal CDFs):
    mean_err       ||mu - mu_ref|| / sqrt(tr Sigma_ref)
    std_err        ||sigma - sigma_ref|| / ||sigma_ref||       (sigma = sqrt(diag Sigma)); per component too
    wcov_err       sqrt(sum (lambda_i - 1)^2), lambda = generalized eigenvalues of (Sigma, Sigma_ref)
    w2             Wasserstein-2 between samples (exact OT; POT if installed, else assignment)
    energy         energy distance between samples
    ce, ce_abs     calibration error: mean over levels p of (p - p_hat)^2 / |p - p_hat|, where
                   p_hat = fraction of reference samples with F(x_ref) <= p, per component, averaged
    cov95          95% coverage, p_hat(0.975) - p_hat(0.025), averaged over components
    lobe           predicted fraction of mass with x_0 > 0 (reference: lobe_ref)
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import linalg, special
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:
    import ot   # POT
except ImportError:          # pragma: no cover
    ot = None

LEVELS = np.array([0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975])


@dataclass
class Mixture:
    means: np.ndarray                  # (M, d)
    covs: Optional[np.ndarray] = None  # (M, d, d)


@dataclass
class Gaussian:
    mean: np.ndarray                   # (d,)
    cov: np.ndarray                    # (d, d)


@dataclass
class Samples:
    x: np.ndarray                      # (N, d)


# ------------------------------------------------------------------ moments and sampling
def moments(pred):
    """(mean (d,), cov (d, d)) of a prediction (mixture: law of total variance)."""
    if isinstance(pred, Gaussian):
        return pred.mean, pred.cov
    x = pred.means if isinstance(pred, Mixture) else pred.x
    mu = x.mean(axis=0)
    xc = x - mu
    cov = xc.T @ xc / x.shape[0]
    if isinstance(pred, Mixture) and pred.covs is not None:
        cov = cov + pred.covs.mean(axis=0)
    return mu, 0.5 * (cov + cov.T)


def _sqrtm_psd(covs):
    covs = 0.5 * (covs + np.swapaxes(covs, -1, -2))
    w, v = np.linalg.eigh(covs)
    return (v * np.sqrt(np.clip(w, 0, None))[..., None, :]) @ np.swapaxes(v, -1, -2)


def sample(pred, n, rng):
    """n samples from a prediction (n <= N for Samples: a random subset without replacement)."""
    if isinstance(pred, Samples):
        x = pred.x
        return x if n >= len(x) else x[rng.choice(len(x), n, replace=False)]
    if isinstance(pred, Gaussian):
        return pred.mean + rng.standard_normal((n, len(pred.mean))) @ _sqrtm_psd(pred.cov).T
    comp = rng.integers(0, len(pred.means), n)
    x = pred.means[comp].copy()
    if pred.covs is not None:
        L = _sqrtm_psd(pred.covs)
        x += np.einsum("nij,nj->ni", L[comp], rng.standard_normal(x.shape))
    return x


def reference_moments(ref_hist, chunk=50):
    """Mean (T, d) and covariance (T, d, d) of a reference sample history (T, N, d), e.g. a memmap."""
    T, N, d = ref_hist.shape
    mu, cov = np.empty((T, d)), np.empty((T, d, d))
    for t0 in range(0, T, chunk):
        x = np.asarray(ref_hist[t0:t0 + chunk], dtype=np.float64)
        m = x.mean(axis=1)
        xc = x - m[:, None]
        mu[t0:t0 + chunk] = m
        cov[t0:t0 + chunk] = np.einsum("tni,tnj->tij", xc, xc) / N
    return mu, cov


# ------------------------------------------------------------------ moment metrics
def mean_err(mu, mu_ref, cov_ref):
    return float(np.linalg.norm(mu - mu_ref) / np.sqrt(np.trace(cov_ref)))


def std_err(cov, cov_ref, per_component=False):
    s, s_ref = np.sqrt(np.clip(np.diag(cov), 0, None)), np.sqrt(np.clip(np.diag(cov_ref), 0, None))
    if per_component:
        return (s - s_ref) / s_ref
    return float(np.linalg.norm(s - s_ref) / np.linalg.norm(s_ref))


def wcov_err(cov, cov_ref):
    lam = linalg.eigh(0.5 * (cov + cov.T), 0.5 * (cov_ref + cov_ref.T), eigvals_only=True)
    return float(np.sqrt(((lam - 1.0) ** 2).sum())), lam


# ------------------------------------------------------------------ distribution distances
def w2(x, y):
    """Exact Wasserstein-2 distance between two sample sets (uniform weights)."""
    C = cdist(x, y, "sqeuclidean")
    if ot is not None:
        return float(np.sqrt(ot.emd2(np.full(len(x), 1 / len(x)), np.full(len(y), 1 / len(y)), C)))
    if len(x) != len(y):
        n = min(len(x), len(y))
        x, y, C = x[:n], y[:n], C[:n, :n]
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].mean()))


def energy(x, y):
    """Energy distance 2E|X-Y| - E|X-X'| - E|Y-Y'| (V-statistic)."""
    return float(2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean())


# ------------------------------------------------------------------ calibration
def marginal_cdf(pred, x, k):
    """Predicted CDF of component k evaluated at points x (n,)."""
    if isinstance(pred, Gaussian):
        s = np.sqrt(max(pred.cov[k, k], 0.0))
        return (x >= pred.mean[k]).astype(float) if s == 0 else special.ndtr((x - pred.mean[k]) / s)
    if isinstance(pred, Samples):
        srt = np.sort(pred.x[:, k])
        return np.searchsorted(srt, x, side="right") / len(srt)
    m = pred.means[:, k]
    if pred.covs is None:
        s = np.zeros_like(m)
    else:
        s = np.sqrt(np.clip(pred.covs[:, k, k], 0, None))
    out = np.empty(len(x))
    pos = s > 0
    for i0 in range(0, len(x), 512):
        xi = x[i0:i0 + 512, None]
        val = np.zeros((len(xi), len(m)))
        if pos.any():
            val[:, pos] = special.ndtr((xi - m[pos]) / s[pos])
        if (~pos).any():
            val[:, ~pos] = (xi >= m[~pos])
        out[i0:i0 + 512] = val.mean(axis=1)
    return out


def calibration(pred, x_ref, levels=LEVELS):
    """dict(curve (levels,) averaged over components, curve_per_dim (d, levels), ce, ce_abs, cov95)."""
    d = x_ref.shape[1]
    per = np.empty((d, len(levels)))
    cov95 = np.empty(d)
    for k in range(d):
        u = marginal_cdf(pred, x_ref[:, k], k)
        per[k] = (u[:, None] <= levels[None, :]).mean(axis=0)
        cov95[k] = (u <= 0.975).mean() - (u <= 0.025).mean()
    curve = per.mean(axis=0)
    return dict(curve=curve, curve_per_dim=per, ce=float(((levels - curve) ** 2).mean()),
                ce_abs=float(np.abs(levels - curve).mean()), cov95=float(cov95.mean()))


def lobe_fraction(pred, k=0):
    """Fraction of predicted mass with x_k > 0."""
    if isinstance(pred, Samples):
        return float((pred.x[:, k] > 0).mean())
    return float(1.0 - marginal_cdf(pred, np.zeros(1), k)[0])


# ------------------------------------------------------------------ all metrics at one time
def evaluate(pred, mu_ref, cov_ref, x_ref_sub=None, rng=None, n_pred=2000, n_w2=1000,
             distances=True, calib=True) -> Dict[str, float]:
    """
    All metrics at one time step. mu_ref / cov_ref: reference moments (from all samples);
    x_ref_sub: a subsample of the reference (for distances, calibration, lobe), e.g. 2000 points.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    mu, cov = moments(pred)
    out = dict(mean_err=mean_err(mu, mu_ref, cov_ref), std_err=std_err(cov, cov_ref))
    out.update({f"std_err_{k}": v for k, v in enumerate(std_err(cov, cov_ref, per_component=True))})
    out["wcov_err"], lam = wcov_err(cov, cov_ref)
    out.update(lam_min=float(lam.min()), lam_max=float(lam.max()))
    out["lobe"] = lobe_fraction(pred)
    if x_ref_sub is not None:
        out["lobe_ref"] = float((x_ref_sub[:, 0] > 0).mean())
        if distances:
            xs = sample(pred, n_pred, rng)
            out["energy"] = energy(xs, x_ref_sub)
            out["w2"] = w2(xs[:n_w2], x_ref_sub[:n_w2])
        if calib:
            c = calibration(pred, x_ref_sub)
            out.update(ce=c["ce"], ce_abs=c["ce_abs"], cov95=c["cov95"])
            out.update({f"cal_{p:g}": v for p, v in zip(LEVELS, c["curve"])})
    return out


def window_means(values: np.ndarray, ts: np.ndarray, windows: Dict[str, Sequence[float]]):
    """Average a metric over time windows {name: (t_start, t_end)} (inclusive)."""
    out = {}
    for name, (a, b) in windows.items():
        m = (ts >= a) & (ts <= b)
        out[name] = float(np.nanmean(values[m])) if m.any() else np.nan
    return out
