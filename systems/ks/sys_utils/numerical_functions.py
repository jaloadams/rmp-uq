# owner: Janice Adams
"""
Kuramoto-Sivashinsky (KS) dynamics and trajectory generation.

    u_t + u u_y + u_yy + u_yyyy = 0,   y in [-a, a) periodic

Paper setup (Section "Kuramoto-Sivashinsky"): a = 25, d = 200 equally spaced
grid points, sampled every dt = 0.02, canonical initial condition
u(y, 0) = sin(y) exp(-(y - 10)^2 / 2).

Discretization: Fourier pseudo-spectral in space (derivatives exact for the
resolved modes; the nonlinear term is written as -(1/2) d/dy (u^2)). Two time
integrators:

  method="etdrk4" (default): exponential time differencing RK4 (Cox & Matthews
      2002, with the Kassam & Trefethen 2005 contour-integral coefficients).
      The standard KS integrator: it treats the stiff linear part
      (-u_yy - u_yyyy) exactly, so the step is set by accuracy, not
      stability. Batched over trajectories, so an ensemble costs about the
      same as one trajectory.
  method="rk45": scipy solve_ivp (adaptive RK45) on the same semi-discrete
      system, as stated in the paper. Explicit RK45 has to resolve the
      fastest linear mode (|k|^4 ~ 2.5e4 at d = 200), so it takes steps of
      ~1e-4 and is slow for long trajectories; use it to cross-check ETDRK4
      on short runs (see check_integrators).

Everything here is plain numpy: data generation doesn't need autograd.
"""

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Grid and initial conditions
# ---------------------------------------------------------------------------

def ks_grid(N=200, a=25.0):
    """N equally spaced points on the periodic domain [-a, a) (endpoint excluded)."""
    return -a + 2.0 * a * np.arange(N) / N


def wavenumbers(N=200, a=25.0):
    """Angular wavenumbers k for numpy's FFT ordering on a domain of length 2a."""
    return 2.0 * np.pi * np.fft.fftfreq(N, d=2.0 * a / N)


def paper_initial_condition(y):
    """The paper's canonical IC: u(y, 0) = sin(y) exp(-(y - 10)^2 / 2)."""
    return np.sin(y) * np.exp(-((y - 10.0) ** 2) / 2.0)


def random_initial_conditions(n, N=200, a=25.0, n_modes=8, amplitude=1.0, rng=None):
    """
    n smooth random initial fields: random combinations of the lowest
    `n_modes` Fourier modes, each field scaled to RMS `amplitude`. After a
    burn-in they land on the chaotic attractor; this just diversifies where
    each training trajectory starts.

    Returns: array [n, N]
    """
    if rng is None:
        rng = np.random.default_rng()
    y = ks_grid(N, a)
    L = 2.0 * a
    u = np.zeros((n, N))
    for m in range(1, n_modes + 1):
        km = 2.0 * np.pi * m / L
        c = rng.normal(size=(n, 1))
        s = rng.normal(size=(n, 1))
        u += c * np.cos(km * y)[None, :] + s * np.sin(km * y)[None, :]
    u -= u.mean(axis=1, keepdims=True)
    u *= amplitude / np.sqrt((u ** 2).mean(axis=1, keepdims=True))
    return u


# ---------------------------------------------------------------------------
# Right-hand side (for RK45 and for checks)
# ---------------------------------------------------------------------------

def ks_rhs(t, u, k):
    """du/dt = -(1/2) (u^2)_y - u_yy - u_yyyy, pseudo-spectral. u: [N] (or [..., N])."""
    u_hat = np.fft.fft(u, axis=-1)
    lin = (k ** 2 - k ** 4) * u_hat
    nonlin = -0.5j * k * np.fft.fft(u ** 2, axis=-1)
    return np.real(np.fft.ifft(lin + nonlin, axis=-1))


# ---------------------------------------------------------------------------
# ETDRK4
# ---------------------------------------------------------------------------

def _etdrk4_coefficients(k, h, n_contour=32):
    """Kassam-Trefethen ETDRK4 coefficients for the linear operator Lk = k^2 - k^4."""
    Lk = k ** 2 - k ** 4
    E = np.exp(h * Lk)
    E2 = np.exp(h * Lk / 2.0)
    r = np.exp(1j * np.pi * (np.arange(1, n_contour + 1) - 0.5) / n_contour)
    LR = h * Lk[:, None] + r[None, :]
    Q = h * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
    f1 = h * np.real(np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR ** 2)) / LR ** 3, axis=1))
    f2 = h * np.real(np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR ** 3, axis=1))
    f3 = h * np.real(np.mean((-4.0 - 3.0 * LR - LR ** 2 + np.exp(LR) * (4.0 - LR)) / LR ** 3, axis=1))
    return E, E2, Q, f1, f2, f3


def integrate_etdrk4(u0, t_final, dt, a=25.0, substeps=8):
    """
    Integrate one or many KS trajectories with ETDRK4.

    Args:
        u0: array [N] or [B, N], initial state(s)
        t_final: integration time
        dt: output spacing; the internal step is h = dt / substeps
        a: half-length of the domain
        substeps: internal ETDRK4 steps per output step (h = 0.0025 at the
            paper's dt = 0.02 with the default 8)

    Returns:
        ts: array [n_out] with n_out = round(t_final / dt) + 1 (ts[0] = 0)
        sol: array [n_out, N] or [B, n_out, N]
    """
    u0 = np.asarray(u0, dtype=float)
    single = u0.ndim == 1
    u = u0[None, :] if single else u0
    B, N = u.shape
    k = wavenumbers(N, a)
    h = dt / substeps
    E, E2, Q, f1, f2, f3 = _etdrk4_coefficients(k, h)
    g = -0.5j * k                     # nonlinear term: N(v) = g * fft(ifft(v)^2)

    def Nl(v_hat):
        return g * np.fft.fft(np.real(np.fft.ifft(v_hat, axis=-1)) ** 2, axis=-1)

    n_out = int(round(t_final / dt))
    sol = np.empty((B, n_out + 1, N))
    sol[:, 0] = u
    v = np.fft.fft(u, axis=-1)
    for n in range(1, n_out + 1):
        for _ in range(substeps):
            Nv = Nl(v)
            a_ = E2 * v + Q * Nv
            Na = Nl(a_)
            b_ = E2 * v + Q * Na
            Nb = Nl(b_)
            c_ = E2 * a_ + Q * (2.0 * Nb - Nv)
            Nc = Nl(c_)
            v = E * v + Nv * f1 + 2.0 * (Na + Nb) * f2 + Nc * f3
        sol[:, n] = np.real(np.fft.ifft(v, axis=-1))
        if not np.all(np.isfinite(sol[:, n])):
            raise FloatingPointError(f"ETDRK4 blew up at output step {n}; reduce dt/substeps.")
    ts = dt * np.arange(n_out + 1)
    return ts, (sol[0] if single else sol)


# ---------------------------------------------------------------------------
# RK45 (paper's stated integrator)
# ---------------------------------------------------------------------------

def integrate_rk45(u0, t_final, dt, a=25.0, rtol=1e-8, atol=1e-8):
    """
    Integrate one KS trajectory with scipy's adaptive RK45 on the
    pseudo-spectral semi-discretization. Slow (stiff), see module docstring.

    Returns: ts [n_out], sol [n_out, N]
    """
    u0 = np.asarray(u0, dtype=float)
    N = u0.shape[-1]
    k = wavenumbers(N, a)
    n_out = int(round(t_final / dt))
    ts = dt * np.arange(n_out + 1)
    res = solve_ivp(ks_rhs, (0.0, ts[-1]), u0, t_eval=ts, args=(k,), method="RK45",
                    rtol=rtol, atol=atol)
    if not res.success:
        raise RuntimeError(f"solve_ivp failed: {res.message}")
    return res.t, res.y.T


def integrate(u0, t_final, dt, a=25.0, method="etdrk4", **kw):
    """Dispatch to integrate_etdrk4 / integrate_rk45. RK45 handles one trajectory at a time."""
    if method == "etdrk4":
        return integrate_etdrk4(u0, t_final, dt, a=a, **kw)
    if method == "rk45":
        u0 = np.asarray(u0, dtype=float)
        if u0.ndim == 1:
            return integrate_rk45(u0, t_final, dt, a=a, **kw)
        out = [integrate_rk45(x, t_final, dt, a=a, **kw) for x in u0]
        return out[0][0], np.stack([s for _, s in out])
    raise ValueError(f"method must be 'etdrk4' or 'rk45', got {method!r}")


# ---------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------

def generate_trajectory_ensemble(n_trajectories, t_length, dt=0.02, N=200, a=25.0,
                                 burn_in=100.0, seed=42, method="etdrk4", ic_amplitude=1.0):
    """
    n_trajectories trajectories from random smooth initial conditions, with
    the first `burn_in` time units discarded so the data lives on the attractor.

    Returns:
        ts: [n_steps] (relative to the end of burn-in), trajectories: [n_traj, n_steps, N]
    """
    rng = np.random.default_rng(seed)
    u0 = random_initial_conditions(n_trajectories, N=N, a=a, amplitude=ic_amplitude, rng=rng)
    ts, sol = integrate(u0, burn_in + t_length, dt, a=a, method=method)
    n_burn = int(round(burn_in / dt))
    return ts[n_burn:] - ts[n_burn], sol[:, n_burn:]


def generate_long_trajectory(t_length, dt=0.02, N=200, a=25.0, burn_in=100.0,
                             u0=None, method="etdrk4"):
    """
    One long trajectory (the paper's training-data scheme), from the paper's
    canonical initial condition unless u0 is given, burn-in discarded.

    Returns: ts [n_steps], trajectory [n_steps, N]
    """
    if u0 is None:
        u0 = paper_initial_condition(ks_grid(N, a))
    ts, sol = integrate(u0, burn_in + t_length, dt, a=a, method=method)
    n_burn = int(round(burn_in / dt))
    return ts[n_burn:] - ts[n_burn], sol[n_burn:]


def check_integrators(t_final=2.0, dt=0.02, N=200, a=25.0, u0=None):
    """
    Integrate the same initial condition with ETDRK4 and RK45 for a short
    time and return the max abs difference over the run (a few orders of
    magnitude below the solution's size if both are right). Short horizons
    only: the system is chaotic, so differences grow like exp(0.11 t).
    """
    if u0 is None:
        u0 = paper_initial_condition(ks_grid(N, a))
    _, s_etd = integrate_etdrk4(u0, t_final, dt, a=a)
    _, s_rk = integrate_rk45(u0, t_final, dt, a=a, rtol=1e-10, atol=1e-10)
    return float(np.abs(s_etd - s_rk).max()), float(np.abs(s_rk).max())


# ---------------------------------------------------------------------------
# Largest Lyapunov exponent (sets T_L = 1 / lambda_max for the evaluation and UQ horizons)
# ---------------------------------------------------------------------------

def largest_lyapunov_exponent(n_ics=8, t_total=1000.0, renorm_every=1.0, dt=0.02, N=200, a=25.0,
                              burn_in=100.0, d0=1e-7, seed=0, substeps=8):
    """
    Benettin two-trajectory estimate of the largest Lyapunov exponent with the same ETDRK4
    discretization as the training data, for n_ics independent starting points (batched).

    Each starting point is burned in onto the attractor; a copy perturbed by d0 (random
    direction) is integrated alongside it; every `renorm_every` time units the separation's
    growth is logged and the separation rescaled back to d0.

    Returns dict(lambda_mean, lambda_std, lambda_per_ic [n_ics], t [K], running [K, n_ics]),
    where running[k] is each starting point's estimate up to t[k] (check it has converged).
    """
    rng = np.random.default_rng(seed)
    u0 = random_initial_conditions(n_ics, N=N, a=a, rng=rng)
    _, sol = integrate_etdrk4(u0, burn_in, dt, a=a, substeps=substeps)
    u = sol[:, -1]
    v = rng.normal(size=u.shape)
    w = u + d0 * v / np.linalg.norm(v, axis=1, keepdims=True)
    n_renorm = int(round(t_total / renorm_every))
    log_growth = np.zeros((n_renorm, n_ics))
    for k in range(n_renorm):
        _, s = integrate_etdrk4(np.concatenate([u, w]), renorm_every, dt, a=a, substeps=substeps)
        u, w = s[:n_ics, -1], s[n_ics:, -1]
        d = np.linalg.norm(w - u, axis=1)
        log_growth[k] = np.log(d / d0)
        w = u + (w - u) * (d0 / d)[:, None]
    t = renorm_every * np.arange(1, n_renorm + 1)
    running = np.cumsum(log_growth, axis=0) / t[:, None]
    lam = running[-1]
    return dict(lambda_mean=float(lam.mean()), lambda_std=float(lam.std(ddof=1)) if n_ics > 1 else 0.0,
                lambda_per_ic=lam, t=t, running=running)
