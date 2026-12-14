# owner: Janice Adams
"""
Lorenz-63 dynamics and trajectory generation.

    dX/dt = sigma (Y - X),  dY/dt = X (rho - Z) - Y,  dZ/dt = X Y - beta Z
    sigma = 10, beta = 8/3, rho = 28 (chaotic regime)

Paper setup: integrated with adaptive RK45 and sampled every dt = 0.01
(the MLP's time step). Largest Lyapunov exponent ~0.902, Lyapunov time ~1.11,
predictability horizon (100x amplification) ~5.11.

Same pattern as systems/lorenz96/sys_utils/numerical_functions.py: plain
numpy + scipy.integrate.solve_ivp, with t_eval at the sampling interval (the
solver's own step is adaptive).
"""

import numpy as np
from scipy.integrate import solve_ivp

SIGMA, BETA, RHO = 10.0, 8.0 / 3.0, 28.0


def lorenz63_rhs(t, x, sigma=SIGMA, beta=BETA, rho=RHO):
    """Right-hand side of Lorenz-63. x: [3]."""
    X, Y, Z = x
    return np.array([sigma * (Y - X), X * (rho - Z) - Y, X * Y - beta * Z])


def generate_trajectory(x0, t_final, dt=0.01, method="RK45", rtol=1e-10, atol=1e-10):
    """
    Integrate Lorenz-63 from x0 over [0, t_final], sampled every dt.

    Returns: ts [n_steps], sol [n_steps, 3]
    """
    x0 = np.asarray(x0, dtype=float)
    n_out = int(round(t_final / dt))
    ts = dt * np.arange(n_out + 1)
    res = solve_ivp(lorenz63_rhs, (0.0, ts[-1]), x0, t_eval=ts, method=method,
                    rtol=rtol, atol=atol)
    if not res.success:
        raise RuntimeError(f"solve_ivp failed: {res.message}")
    return res.t, res.y.T


def random_initial_conditions(n, scale=10.0, center=(0.0, 0.0, 25.0), rng=None):
    """n random initial conditions ~ N(center, scale^2 I); burn-in puts them on the attractor."""
    if rng is None:
        rng = np.random.default_rng()
    return np.asarray(center)[None, :] + scale * rng.normal(size=(n, 3))


def uniform_initial_conditions(n, low=-15.0, high=15.0, rng=None):
    """n random initial conditions ~ U[low, high]^3 (the original Colab training data)."""
    if rng is None:
        rng = np.random.default_rng()
    return low + (high - low) * rng.random((n, 3))


def generate_trajectory_ensemble(n_trajectories, t_length, dt=0.01, burn_in=5.0, seed=42,
                                 ic_scale=10.0, method="RK45", rtol=1e-10, atol=1e-10,
                                 ic_dist="normal", ic_low=-15.0, ic_high=15.0):
    """
    n_trajectories trajectories from random initial conditions, first
    `burn_in` time units discarded (burn_in=0 keeps the whole trajectory).

    ic_dist: "normal" -> N((0, 0, 25), ic_scale^2 I);
             "uniform" -> U[ic_low, ic_high]^3 (the original Colab scheme).

    Returns:
        ts: [n_steps] (relative to the end of burn-in), trajectories: [n_traj, n_steps, 3]
    """
    rng = np.random.default_rng(seed)
    if ic_dist == "normal":
        x0s = random_initial_conditions(n_trajectories, scale=ic_scale, rng=rng)
    elif ic_dist == "uniform":
        x0s = uniform_initial_conditions(n_trajectories, low=ic_low, high=ic_high, rng=rng)
    else:
        raise ValueError(f"ic_dist must be 'normal' or 'uniform', got {ic_dist!r}")
    n_burn = int(round(burn_in / dt))
    sols = []
    for x0 in x0s:
        ts, sol = generate_trajectory(x0, burn_in + t_length, dt=dt, method=method, rtol=rtol, atol=atol)
        sols.append(sol[n_burn:])
    return ts[n_burn:] - ts[n_burn], np.stack(sols)


def generate_long_trajectory(t_length, dt=0.01, burn_in=5.0, x0=(1.0, 1.0, 1.0),
                             method="RK45", rtol=1e-10, atol=1e-10):
    """
    One long trajectory (the paper's training-data scheme), burn-in discarded.

    Returns: ts [n_steps], trajectory [n_steps, 3]
    """
    n_burn = int(round(burn_in / dt))
    ts, sol = generate_trajectory(x0, burn_in + t_length, dt=dt, method=method, rtol=rtol, atol=atol)
    return ts[n_burn:] - ts[n_burn], sol[n_burn:]
