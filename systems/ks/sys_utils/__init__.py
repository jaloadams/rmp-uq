# owner: Janice Adams
"""
Kuramoto-Sivashinsky system package (MLP time-stepper; paper revision experiments).

  numerical_functions.py -- KS on [-25, 25), d = 200, pseudo-spectral; ETDRK4 (default) or RK45;
                            largest_lyapunov_exponent
  dataset_utils.py       -- training data (two schemes, DATA_MODE switch) + DataModule
  models.py              -- MLP size presets (paper: 4 hidden layers x 256)
  model_utils.py         -- config_key / gen_model_path; save/load from uqcore
  plotter_utils.py       -- space-time plots + uqcore plotting with grid-point labels
  train.py               -- train_model (shared by base_train / train_sweep), probe_training (timing)

Everything model-agnostic lives in uqcore/ at the repo root.
"""
