# Examples

A learning path through bunobee's model classes (`DLT`, `SSP`, `HierarchicalCount`). They share one contract:
configure, `fit`, `predict`. Three things swap independently: the inference method, the `SSP` filter, and the
observation family. Each directory below is one step on the path, and each notebook teaches one idea. Every notebook
runs in 5 minutes or less on a CPU, on synthetic data from `bunobee.datasets`. Only the case studies use real data.

`playground/` is research history. Start here instead.

## Learning path

Work through the sections in order. Each notebook lists the earlier notebooks it builds on under **Prerequisites**.

| Section | What it covers | Status |
|---|---|---|
| `00_start_here/` | A first `fit` and `predict`, and the `(sample, time, series)` forecast layout | 3 notebooks |
| `01_inference/` | Swapping the inference method: `NUTS`, `SVI`, `MAP`, `SeedEnsemble` | 3 notebooks |
| `02_dlt/` | `DLT`: trend and damping, regressors, the observation family, the in-sample fit | 4 notebooks |
| `03_ssp/` | `SSP`: priors, filters, smoothing, `StateSpace`, a custom `Filter`, disclosed states | 6 notebooks |
| `04_hierarchical_count/` | `HierarchicalCount`: hierarchies, components, count families and the gate, scaling | 4 notebooks |
| `05_composing/` | Combining the swaps, and what does not swap | 1 notebook |
| `06_case_studies/` | End-to-end fits: the real M5 aggregate panel, and recovering coefficients from a known truth | 2 notebooks |

## Notebooks

| Notebook | What it teaches | Runtime (CPU) |
|---|---|---|
| [`_template.ipynb`](_template.ipynb) | The skeleton every notebook follows; its body is a small `SSP` fit and forecast | < 1 min |
| [`00_start_here/01_first_forecast`](00_start_here/01_first_forecast.ipynb) | Configure, `fit`, `predict`: a first `SSP` forecast and its 90% band | < 1 min |
| [`00_start_here/02_predict_contract`](00_start_here/02_predict_contract.ipynb) | The `predict` contract of every model: future-only inputs and `horizon`, `in_sample`, and the `time` and `in_sample` coordinates | < 1 min |
| [`00_start_here/03_working_with_draws`](00_start_here/03_working_with_draws.ipynb) | The `(sample, time, series)` draws, `draw_quantiles`, plotting bands, and summing draws for a total | < 1 min |
| [`01_inference/01_nuts`](01_inference/01_nuts.ipynb) | `NUTS`'s warmup, samples and chains, r_hat and ESS from `idata_`, and what a too-short warmup looks like | < 1 min |
| [`01_inference/02_svi_and_map`](01_inference/02_svi_and_map.ipynb) | One `SSP` fitted by `NUTS`, `SVI` and `MAP`: time to fit against the uncertainty of the posterior and the forecast | < 1 min |
| [`01_inference/03_svi_subsample`](01_inference/03_svi_subsample.ipynb) | `SVI(subsample=k)` on a 2,000-series `HierarchicalCount` panel against a whole-panel fit, scored by level | < 1 min |
| [`02_dlt/01_trend_and_damping`](02_dlt/01_trend_and_damping.ipynb) | `DLT`'s `lev_sm`, `slp_sm` and `theta`, the level and slope in `idata_`, and choosing the damping `theta` on held-out steps | < 1 min |
| [`02_dlt/02_regressors`](02_dlt/02_regressors.ipynb) | A `RegressionScheme`'s signs and priors, `covariates_future`, `get_regression_summary`, and a forecast split into trend and regressors | < 1 min |
| [`02_dlt/03_observation_families`](02_dlt/03_observation_families.ipynb) | `obs=Normal()` against `obs=StudentT()` on a series with and without outliers: `sigma`, `nu`, the coefficient and the forecast band | < 1 min |
| [`02_dlt/04_in_sample`](02_dlt/04_in_sample.ipynb) | `DLT`'s in-sample one-step-ahead fit, its `mu_samples` and `noise_embed` bands, and residual autocorrelation as a check of `lev_sm` | < 1 min |
| [`03_ssp/01_priors`](03_ssp/01_priors.ipynb) | The parts of an `SSP` prior on the natural scale, an outside estimate of a state through `a_obs` / `P_obs` and `SspPrior`, the prior on the filter's scale, and `build_forecast_design` | < 1 min |
| [`03_ssp/02_filters`](03_ssp/02_filters.ipynb) | `filter=EKF()` against `filter=Linear()`: the link each brings, what `sigma_q` means, and how a small positive coefficient's forecast spreads | < 1 min |
| [`03_ssp/03_smoothing_and_in_sample`](03_ssp/03_smoothing_and_in_sample.ipynb) | Filtered states in `idata_` against smoothed ones from `filter.smooth`, `predict(in_sample=True)`'s smoothed draws, and why a fit does not score a forecast | < 1 min |
| [`03_ssp/04_state_space`](03_ssp/04_state_space.ipynb) | `StateSpace`'s fields and shapes, the diagonal `P0` and `sigma_q`, its shape errors, one posterior draw rerun by hand, and `jax.vmap` over a batch | < 1 min |
| [`03_ssp/05_custom_filter`](03_ssp/05_custom_filter.ipynb) | A `Filter` with no base class: a sequential Kalman filter, tested against `Linear`, then fitted, forecast and smoothed through `SSP` | < 1 min |
| [`03_ssp/06_disclosed_states`](03_ssp/06_disclosed_states.ipynb) | How hard `a_obs` / `P_obs` pull, what a wrong disclosure costs, `extend_states_prior_nearest` / `_smoothed`, `combine_states_priors` | < 1 min |
| [`04_hierarchical_count/01_hierarchy`](04_hierarchical_count/01_hierarchy.ipynb) | `Hierarchy.from_frame`'s levels, `aggregate_draws` to every level, why you sum the draws and not the quantiles, and `level_scores` | < 1 min |
| [`04_hierarchical_count/02_components`](04_hierarchical_count/02_components.ipynb) | `Seasonal`, `DayOfMonth`, `Events`, `Fourier`, `Regressor` and `GroupShocks`, their sites in `idata_`, and what `pool_by` buys | < 1 min |
| [`04_hierarchical_count/03_count_families`](04_hierarchical_count/03_count_families.ipynb) | `NegBin2` against `Poisson` on counts with and without extra variance, and the gate: `stockout_gate` and `gate_future` | < 1 min |
| [`04_hierarchical_count/04_scaling`](04_hierarchical_count/04_scaling.ipynb) | The default inference, `SVI(subsample=k)` against `MAP` on 5,000 series, and a shared bias that only shows at the top of the hierarchy | < 1 min |
| [`05_composing/01_swap_matrix`](05_composing/01_swap_matrix.ipynb) | The inference × filter × observation-family grid of `DLT`, `SSP` and `HierarchicalCount`, two swaps on one model, and why the empty cells are empty (`SSP`'s likelihood is its filter's Gaussian one) | < 1 min |
| [`06_case_studies/01_m5_aggregate`](06_case_studies/01_m5_aggregate.ipynb) | Real data: `DLT` on the weekly M5 total and `HierarchicalCount` on its nine daily series, the coverage of every level by `level_scores`, and the two models' forecasts of the same four weeks | < 1 min |
| [`06_case_studies/02_coefficient_recovery`](06_case_studies/02_coefficient_recovery.ipynb) | Recovering a drifting level and two drifting coefficients with `SSP(filter=Linear())`, scored against the truth, and what disclosing the coefficients over a few windows with `a_obs` / `P_obs` buys on the other days | ~1 min |

When you add a notebook, add a row here in path order.

## Writing a notebook

Copy [`_template.ipynb`](_template.ipynb) to `examples/<NN_section>/<NN_topic>.ipynb` and keep its sections, in
order:

1. **Title**, with a sentence or two on the question the notebook answers.
2. **You'll learn**: three bullets.
3. **Prerequisites**: relative links to the earlier notebooks it builds on.
4. **Expected runtime** on a CPU, with the default parameters. Keep it at 5 minutes or less.
5. **Parameters**: one code cell tagged `parameters` that holds every sampling size. Use the names in
   [`fast_params.yaml`](fast_params.yaml) (`num_warmup`, `num_samples`, `num_chains`, `svi_steps`, `num_draws`) for
   the sizes they describe, so the manual run can shrink them. Add a name to that file if a new kind of size needs
   one.
6. **Setup**: imports and data. Synthetic data comes from `bunobee.datasets`, not from helpers copied into the
   notebook.
7. **Body**: the one idea. A "swap" notebook changes one axis and keeps everything else fixed.
8. **Try next**: what to change, and the next notebook.

Run the notebook locally before you commit it (see below). Commit it **stripped**. CI's `notebooks` job fails a
notebook under `examples/` that has outputs or sets `keep_output`. The development section of the
[top-level README](../README.md#development) sets up the `nbstripout` filter that strips them on commit.

## Running the notebooks

The notebooks do not run on pull requests. The **Run examples** workflow
([`run-examples.yaml`](../.github/workflows/run-examples.yaml)) runs them on demand, e.g. before a release: start it
from the Actions tab, or with `gh workflow run run-examples.yaml --ref <branch>`. GitHub lists a manual workflow
only once it is on the default branch; until then, run the script locally. Its optional `notebooks` input
takes paths or directories (default `examples`). It runs each notebook with
[papermill](https://papermill.readthedocs.io), which injects the fast sizes of `fast_params.yaml` after the
`parameters` cell. The run fails if any notebook raises. The executed copies are uploaded as the `executed-examples`
artifact.

To do the same locally, from the repo root:

```bash
pip install -e ".[optim,tune,notebook]" papermill ipykernel matplotlib
.github/scripts/run_examples.sh                          # every tracked notebook under examples/
.github/scripts/run_examples.sh examples/_template.ipynb # one notebook, or a directory
```

A directory runs only the notebooks git tracks, so pass a new notebook by its path.
