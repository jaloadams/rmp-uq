# owner: Janice Adams
"""
Lorenz-63 system package (MLP time-stepper; paper revision experiments).

  numerical_functions.py -- Lorenz-63 RHS and trajectory generation (solve_ivp RK45)
  dataset_utils.py       -- training data (two schemes, DATA_MODE switch) + DataModule
  models.py              -- MLP size presets (paper: 3 hidden layers x 64)
  model_utils.py         -- config_key / gen_model_path; save/load from uqcore
  plotter_utils.py       -- Lorenz-63 plots + uqcore plotting with x/y/z labels

Everything model-agnostic (rollouts, Monte Carlo, the MLP itself, training
module, DataModules) lives in uqcore/ at the repo root.
"""
