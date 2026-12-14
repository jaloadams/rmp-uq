# Uncertainty propagation in auto-regressive random neural network models

Code for J. Adams and D. Venturi, *Uncertainty propagation in auto-regressive random neural network models*.
It implements single-Gaussian moment propagation (Algorithm 1), Monte Carlo (Algorithm 2), Resampled Moment
Propagation (Algorithm 3), the nominal error curves and the adaptive resampling rule (Algorithms 4–6), and the
Lorenz-63 and Kuramoto–Sivashinsky (KS) experiments of Section 8.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

All computations run on the CPU in double precision. Timings in the paper (Table 4) are from a Mac Studio (M3 Ultra).

## Layout

```
uqcore/                     shared library
  uq_propagation.py         Algorithms 1 and 3 (linearized_rollout), resampling
  uq_jacobians.py           combined Jacobian [J_x, J_theta] and the one-step moment update (Eqs. 53, 54)
  uq_linerr.py              linearization error (Section 6.2, Appendix B; Algorithms 5, 6), nominal curves
  uq_coherence.py           cross-covariance loss (Section 7.2, Appendix C; Algorithm 4)
  uq_monte_carlo.py         Monte Carlo with the full network (Algorithm 2)
  uq_metrics.py             error measures of Section 8 (Eqs. 72, 73, W2)
  mlp.py, lightning_modules.py, param_utils.py, param_uncertainty.py, ...   models and parameter handling
  paper_style.py            figure style
systems/lorenz63/           Lorenz-63 (Section 8.1)
systems/ks/                 Kuramoto–Sivashinsky (Section 8.2)
systems/linear_toy/         linear example of the cross-covariance reset (Appendix C.3)
systems/run_clean_timing.sh, timing_summary.py    Table 4
```

## Included data

- The two trained networks used in the paper, with the per-parameter mean and standard deviation over the last
  training epochs (Table 2): `systems/*/Data/Trained Models/*/` (`model.ckpt`, `stats.pt`).
- The mean initial state of the KS experiments: `systems/ks/Data/ks_initial_state.npy` (200 values).

Training data, Monte Carlo ensembles and UQ runs are not included; the scripts below regenerate them into each
system's `Data/` folder. Run every script and notebook from its own folder (`systems/lorenz63`, `systems/ks`, ...).

## Reproducing the paper

### Lorenz-63 (`systems/lorenz63`)

Settings (model, scaling factor, starting points, horizon, seeds) are in `sys_utils/revision_config.py`.

| Step | Command | Produces |
|---|---|---|
| 1 | `python run_colab_batch.py --plan` | list of runs and estimated time |
| 2 | `python -u run_colab_batch.py` | Monte Carlo references, all Algorithm 1 / 3 runs, scores (`Data/UQ metrics/`) |
| 3 | `MLP_Lorenz63_paper_figures.ipynb` | Figures 2–8, Table 3 |
| 4 | `MLP_Lorenz63_rml_check.ipynb` | Appendix B.3 (multilinear vs switching remainder) |
| 5 | `MLP_Lorenz63_scaling_sweep.ipynb` | sensitivity to the parameter scaling factor (`--groups scalemain` in step 2) |
| 6 | `MLP_Lorenz63_evaluate_models.ipynb` | one-step prediction error of the trained network |

`MLP_Lorenz63_base_train.ipynb` trains a network with the setup of Table 1. The paper uses the included network.

### Kuramoto–Sivashinsky (`systems/ks`)

| Step | Command | Produces |
|---|---|---|
| 1 | `MLP_KS_generate_mc_data.ipynb` | Monte Carlo references, 3000 samples (short window: `SCALING_FACTOR = 5`, `STATE_STD_SCALING = 0.1`, 500 steps; long window: `0.1`, `0.001`, 2500 steps) |
| 2 | `python -u run_overnight.py <run names>` | Algorithm 3 runs (named configurations in `RUNS`; e.g. `fixed20`, `trace_trigger`, `long_fixed500`, `long_trace_trigger`) |
| 3 | `MLP_KS_linerr_nominal_vs_tau.ipynb`, `MLP_KS_crosscov_L_vs_tau.ipynb`, `python -u run_nominal_tau1000.py` | nominal error curves |
| 4 | `MLP_KS_paper_figures.ipynb` | Figures 9–11, Table 5, errors of Table 4 |
| 5 | `MLP_KS_rml_check.ipynb` | Appendix B.3 (KS) |
| 6 | `MLP_KS_evaluate_models.ipynb` | one-step prediction error of the trained network |

A full KS run takes hours (Table 4) and 27–53 GB of memory.

### Cost (Table 4)

```bash
cd systems && bash run_clean_timing.sh      # one run at a time; writes timing/clean_timing.csv and clean_timing_summary.txt
```

### Linear example (`systems/linear_toy`)

`LinearToy_reset_check.ipynb`: Algorithm 3 on x_{t+1} = A x_t + G theta against the exact covariance and the
prediction of Eq. (C.5).

## Known limitations of this release

- The paper's KS short-window reference is the original 3000-sample Colab ensemble, which is not included;
  `MLP_KS_paper_figures.ipynb` reads it from `Data/legacy_colab_extras/`. A reference regenerated with
  `MLP_KS_generate_mc_data.ipynb` has the same distribution but different samples.
- `run_colab_batch.py` also defines run groups for analyses that are not in the paper.

## Citation

TODO

## License

TODO
