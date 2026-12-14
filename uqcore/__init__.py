# owner: Janice Adams
"""
uqcore -- model-agnostic UQ machinery shared by every system in this repo:
the MLP systems (systems/lorenz63, systems/ks) and the FNO systems
(systems/lorenz96, systems/kolmogorov).

What lives here
----------------
  UQ algorithms
    uq_jacobians.py         -- combined state+parameter Jacobian (J_x, J_theta)
                               and the one-step Gaussian moment pushforward.
    uq_propagation.py       -- Algorithm 1 (single Gaussian) and Algorithm 3
                               (Resampled Moment Propagation): linearized_rollout,
                               propagate_full_gaussian / propagate_point_particles,
                               the resampler, save/load of rollout state.
    uq_monte_carlo.py       -- Algorithm 2 (full, non-linearized MC baseline).
    uq_lowrank.py           -- low-rank (U W^T) state-parameter cross-covariance
                               propagate_fn for Algorithm 3.
  Parameters
    param_utils.py          -- flatten/assign parameters as one flat real vector
                               (complex FNO weights split real/imag; plain
                               concatenation for an all-real MLP).
    param_uncertainty.py    -- recenter a model at its recent-epoch mean parameters.
  Models and training
    lightning_modules.py    -- RegressionModule (== FNORegressionModule): training
                               wrapper + per-epoch parameter-history buffer +
                               autoregressive rollout. Used for MLPs and FNOs.
    mlp.py                  -- MLP time-stepper (Leaky ReLU), build_mlp.
    fno.py                  -- build_fno / count_params around neuralop's FNO.
    model_io.py             -- save_model / load_model (desc.txt + model.ckpt + stats.pt).
  Data and plotting
    data_utils.py           -- (input, target) pairs and DataModules: split by
                               trajectory (TrajectoryDataModule) or by pair
                               (PairSplitDataModule, the MLP paper's scheme).
    plotting.py             -- loss curves, mean +/- sigma time series,
                               space-time heatmaps, corner (joint/marginal) plots.
    run_summaries.py        -- RunLoader: load saved MC / Alg. 1-3 runs as small
                               cached summaries for the *_plots notebooks.

What does NOT live here (stays in systems/<name>/sys_utils/)
-------------------------------------------------------------
  - The dynamical system itself and data generation (an ODE/PDE solver, or a
    loader for a pre-generated dataset).
  - Architecture presets (sizes chosen for that system's state dimension).
  - Checkpoint/dataset path naming (config_key strings): the path builders in
    uq_monte_carlo.py / uq_propagation.py take an opaque `config_key`, and
    each system's model_utils.py owns the fingerprint format.
  - System-specific plots (Lorenz-63 attractor, 2D field snapshots, ...).

Importing
---------
Not an installable package (yet): notebooks in systems/<name>/ put the repo
root on sys.path (`sys.path.insert(0, os.path.abspath(os.path.join("..", "..")))`)
and then `from uqcore import uq_propagation as uqp`.

Shape convention
-----------------
Every function here that touches model input/output takes an explicit
`state_shape: Tuple[int, ...]` (e.g. (C, N) for a 1D field, (C, H, W) for a
2D field) rather than assuming a fixed number of spatial axes. States
themselves are always passed around flattened as (d,) or (M, d) with
d = prod(state_shape), and reshaped to (1, *state_shape) only right before
calling the model -- see uq_jacobians.py's module docstring for the one
place this matters for performance (the per-output-scalar Jacobian loop
scales with d, not with parameter count).
"""
