# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

> **Note:** the `0.0.6` build on PyPI (and the `v0.0.6` tag) was cut from commit `ad0b994`, not the release
> commit `b2f9216`, because `main` was not bumped to a dev version after the release. It therefore already
> includes the `get_coef_sign_fraction`, `get_regression_summary` and `get_forecast_decomposition` additions below.

### Added

- An `examples/` tree for the learning-path notebooks (#229). `examples/README.md` indexes them and lists the path's
  sections. `examples/_template.ipynb` is the skeleton every notebook follows, with one `parameters` cell that holds
  every sampling size. The manual **Run examples** workflow (`run-examples.yaml`, `workflow_dispatch` only) runs every
  notebook with papermill and injects the fast sizes of `examples/fast_params.yaml`. It fails if any notebook raises.
  Locally, run `.github/scripts/run_examples.sh`.
- `bunobee.datasets.make_ssp_panel(...)` and `make_count_panel(...)`, seeded synthetic panels with a known truth for
  the example notebooks (#228). `make_ssp_panel` returns an `SspPanel`: training and forecast `y` / `Z` of series
  sharing a drifting level and positive regressor effects, a matching natural-scale prior that `SSP` takes as it is,
  and the true states, `sigma_h` and `sigma_q`. `make_count_panel` returns a `CountPanel`: negative binomial counts
  over stores and departments as dated DataFrames, the hierarchy frame `meta` (and `hierarchy`), `weekday` and
  `promo` covariates for the training and forecast days, and the true log levels, weekday patterns, promotion
  effects and means. The same seed gives the same panel.
- `SSP.predict(Z_future, ..., in_sample=True)` puts draws of the training steps in front of the forecast (#215).
  For each posterior draw of `sigma_h` and `sigma_q`, the filter's `smooth` reruns on the training data, and
  `mu_samples` is `Z . natural(at_smooth)`. With `noise_embed=True`, the draw's observation noise
  `N(0, sigma_h²)` is added to give the in-sample predictive distribution of the training `y`, which
  `idata_["mu"]` (the filtered mean, without noise) is not. `time` is then `0 .. T+h-1`, with `in_sample` `True`
  on the `T` training steps, and a `Z_future` with 0 steps gives the in-sample draws alone. The forecast steps are
  the draws of `in_sample=False` with the same seed, draw for draw: the training steps' noise comes from a NumPy
  generator of their own. `fit` now keeps its filter inputs for the smoother.
- A `Filter` protocol in `bunobee.models.ssp.filters`, exported from `bunobee.models.ssp`, with two filters
  `EKF(exponent=0.5, match="mean")` and `Linear()` (#213). A filter owns what depends on it: its forecast `link` (`"exp"` /
  `"identity"`), `check(ss)` of a `StateSpace`, `prepare(prior)` (the a-space transform `transform_to_ekf_st` for
  `EKF`, the prior as is for `Linear`), `filter(ss, y, mask)` returning `(lp, at, Pt)`, `smooth(ss, y, mask)`,
  `natural(a, positivity)` (the clipped `exp(k * a)` map for `EKF`, the identity for `Linear`) and
  `forecast(idata, Z_future, ...)`, which is `forecast_ssp` with the filter's link and raises on a posterior whose
  `link` / `exponent` attrs name another filter. The filters wrap the multi-series kernels and their RTS smoothers;
  `SSP` runs on them (#214).
- `kalman_rts_smoother_1d_ekf_st` in `bunobee.models.ssp.kalman_1d_st_ekf` — an extended RTS smoother for the
  multi-series EKF (#212), taking `kalman_filter_1d_ekf_st`'s arguments (fusion, `mask` and `positivity` included)
  and returning the smoothed a-space state means and full covariances over the fitted steps. With no positivity
  states it equals `kalman_rts_smoother_1d_st` run with `P0 + diag(σ_q²)`; with them it is the usual
  extended-smoother approximation. The smoothed moments at the last step are the filtered ones.
- `bunobee.models.ssp.StateSpace`, a frozen container of the filter-scale arrays of one SSP fit (#211): `a0 (S,)`,
  `P0 (S,)` and `sigma_q (S,)`, both diagonal, `Z (T, N, S)`, `sigma_h (N,)`, `positivity (S,)` and optional
  `a_obs` / `P_obs (T, S)`, given together. It reads `S`, `N`, `T` from `Z` and checks every shape once when built,
  raising a `ValueError` that names the field and its expected shape. It is a JAX pytree, so it passes through
  `jax.jit` and `jax.vmap`; JAX rebuilds it without the check, so a stacked batch of them can be mapped over. No
  transition matrix: the states are random walks.
- `HierarchicalCount.predict(..., in_sample=True)` puts count draws of the training days in front of the forecast
  (#210): posterior predictive draws of the fitted model, from the fitted terms (the walk's and the shocks' training
  sites included) and the gate of `fit`, so a fit can be checked against its training counts. `time` is then
  `0 .. T+h-1` with `in_sample` `True` on the `T` training days, and `horizon=0` gives the in-sample draws alone.
  The forecast days are the draws of `in_sample=False` with the same seed, draw for draw: the training days' counts
  come from a NumPy generator of their own. `fit` now keeps its gate for these draws.
- `bunobee.models.blocks.stockout_gate(y, gate=None, window=28, alpha=1e-4)` builds a gate for
  `HierarchicalCount.fit` that also drops likely stock-outs (#198). A run of consecutive listed zeros is gated out
  when, with `S` units sold on the `n` listed days within `window` days on either side of it, the Poisson-gamma
  chance `(n / (n + L)) ** (S + 1/2)` of `L` zeros is below `alpha`. The check repeats without the runs already
  gated, so two stock-outs close together do not hide each other. It returns a float gate with the shape of `y`,
  keeping the given `gate` elsewhere and 0 on NaN days. On a synthetic panel it flags every injected stock-out and
  none of the zeros of the intermittent series, and a fit with its gate recovers the level at the origin that
  stock-outs reaching the origin had pulled down by more than a factor of e.
- `bunobee.reorder_draws(draws, template, seed=0)`, a Schaake shuffle that gives forecast draws the cross-series
  dependence of a template, after the model and for any model (#197). For each step and series it sorts the draws and
  places them at the ranks of the template's samples, e.g. past windows of the actuals with the draws' `(sample, time,
  series)` shape, so the sums up a `Hierarchy` spread as the series moved together in history. Each series' draws
  keep their values, so `level_scores` at the bottom level is unchanged. Ties in the template are broken at random by
  `seed`. It takes an array, a `DataArray` or the dataset `predict` returns and gives back the same; coords along
  `sample` other than `sample`, such as `SeedEnsemble`'s `fit_seed`, are dropped. On a panel whose series have
  correlation 0.6, independent draws reordered to a correlated template give the total the template's spread, and its
  95% interval covers near its nominal rate instead of about 60%.
- `SVI(stratify_by=, average_last=)` and the same options on `MAP` (#196). `stratify_by`, a level of the model's
  hierarchy by name or a `Level`, draws each step's `subsample` series from every group of the level, at least one
  per group and otherwise in proportion to the group's size, so a small group is in every minibatch when the
  subsample is at least the number of groups. It needs `subsample`, and a level name needs a model with a
  `hierarchy=`; both raise a clear error otherwise. `average_last=n` keeps the guide parameters averaged over the last
  `n` steps instead of those of the last step, and draws the posterior at them, so the noise of the final steps does
  not pass into it. The defaults, `None`, keep today's fits at the same seed.
- `bunobee.models.SeedEnsemble(model, seeds=3)` fits a copy of any `Forecaster` per seed and pools their forecast
  draws (#195). `fit` and `predict` take the model's own arguments; the ensemble sets each fit's seed, and member `i`
  forecasts with seed `seed + i`. The forecast concatenates every member's draws along `sample`, so
  `forecast_samples` keeps its `(sample, time, series)` dims, with `sample` renumbered and a `fit_seed` coord naming
  the fit of each draw. The fits are kept on `members_`. On a synthetic count panel, the seed-to-seed sd of a
  `HierarchicalCount` forecast quantile is several times smaller for three pooled SVI fits than for one.
- `BlockWalk(pool_by=, pool_scale=)` lets the level walk of `HierarchicalCount` be shared by the groups of a
  hierarchy level (#194). The walk of series `i` is then the walk of its group plus its own, each zero on the last
  training block and with its own `HalfNormal` step scale. The shared walk moves the group's series together in
  training and over the forecast, one step per block of the horizon, so its uncertainty survives the sum up the
  hierarchy. Its sites are `"<name>/group_walk_scale"`, `"<name>/group_walk/step"` and, forecasting,
  `"<name>/group_walk/future"`. On a panel whose level moves with its group, the total's intervals cover close to
  their nominal rate with it and far below without. `pool_by=None`, the default, keeps the sites and draws of the
  walk per series.
- `bunobee.level_scores(draws, actual, hierarchy, quantiles, intervals=, history=, weights=)` scores forecast draws
  at every level of a `Hierarchy` (#192). It takes the `(sample, time, series)` draws of `SSP.predict`, `DLT.predict`
  and `HierarchicalCount.predict` as they are, sums them and the actuals up each level, and returns an `xr.Dataset`
  with `pinball` `(level, quantile)`, the pinball loss of each quantile averaged over the steps and groups, and
  `coverage` `(level, interval)`, the fraction of actuals inside each central interval. `history`, the in-sample
  actuals, scales each group's loss by its mean absolute one-step change from its first nonzero value, and `weights`,
  one per series, weighs the groups by their summed weight, as in M5's WSPL. The defaults are M5's nine quantiles and
  its 50%, 67%, 95% and 99% intervals.
- `SSP(filter=FilterSpec(...))` fits with a filter of your own without editing the global `FILTERS` (#175). The
  filter's call is written down as the `SspFilter` protocol. The optional `FilterSpec.forecast`, an `SspForecast`,
  replaces `forecast_ssp` in `SSP.predict`, so a filter with other state dynamics or another observation model is
  forecast by the model it was fitted with. The optional `FilterSpec.name` goes in `idata.attrs["filter"]`, so a
  `functools.partial` filter works. `SSP` checks the spec when it is built: `fn` must be callable, and `link` must
  be a `forecast_ssp` link unless `forecast` is given. `FilterSpec`, `SspFilter` and `SspForecast` are exported from
  `bunobee.models.ssp`. The `"ekf"` and `"linear"` filters are unchanged.
- `bunobee.models.count.HierarchicalCount`, a pooled count model of many series (#182), the general form of Juan
  Orduz's hierarchical M5 state space model built from `bunobee.models.blocks`, `bunobee.models.obs`,
  `bunobee.models.inference` and `bunobee.hierarchy`. `HierarchicalCount(level, components, obs, hierarchy,
  inference)` adds terms on the log scale: `Level(anchor=RecentMean(days), walk=BlockWalk(block, n_blocks),
  scale_by, shift_by)`, the recent mean at the origin plus an intercept, a shift per group and a walk over blocks that
  is zero on the last training block; `Seasonal(period, pool_by=None, deviation=None, index=None)`, a zero-sum
  pattern per series by default, or pooled per group with series deviations; `DayOfMonth(pool_by)`;
  `Events(pool_by, keys, n_events=None)`; `Fourier(period, order, pool_by)`; `GroupShocks(by, period)`; and
  `Regressor(name, pool_by)` for a covariate such as SNAP. `pool_by` names a level of the hierarchy whose groups share
  an effect, `None` for one per series. Each component's sites are `"<name>/<site>"`, and any object with `name`,
  `keys` and `contribute(ctx)` is a component. `fit(y, covariates, gate=...)` takes `(n_obs, n_series)` counts
  (NaN is a gated day). `predict(covariates_future, gate_future=..., num_draws=...)` takes the posterior draws in
  chunks. Each chunk gets a forecast-only pass for the mean and the observation parameters over the horizon, then the
  family's NumPy sampler draws the counts. It returns `forecast_samples` as `(sample, time, series)`, which
  `aggregate_draws` and `draw_quantiles` take as they are. The default is `NegBin2()` fitted by
  `SVI(subsample=1500, steps=3000)` on Orduz's `LinearOneCycle` schedule from `init_to_median`; a panel of at most
  1,500 series is fitted whole. Rebuilt on the class with Orduz's terms, the M5 evaluation window scores a mean
  WSPL of 0.16228 over seeds 42 to 46 (the previous benchmark's 0.16272); at seed 42 it is 0.16049 (the previous
  benchmark's 0.16302).
- `SVI(schedule=...)` and `MAP(schedule=...)` take an `optax` learning rate schedule in place of the one-cycle cosine
  (#182). `NegBin2(dispersion_pool_by, deviation_by=..., deviation_scale=1)` gives every series its own
  log-concentration around its group's, with a `HalfNormal(deviation_scale)` spread shared by the groups of
  `deviation_by`: the dispersion of Orduz's M5 model.
- `bunobee.models.obs`, pluggable observation families (#181). The `ObsFamily` protocol has `sample_params(name,
  series=None)`, which registers the family's priors as `"<name>/<param>"` sites (bare names with `name=None`) and
  returns the parameters; `dist(mean, params, gate=None)`, the NumPyro likelihood; `sample(rng, mean, params,
  gate=None)`, a NumPy forecast sampler; `support` (`"real"`, `"positive"` or `"count"`); and `param_names`. The
  families are `Normal(sigma_scale=5)`, `StudentT(min_nu=5, max_nu=40, sigma_scale=5)`, `Poisson()` and
  `NegBin2(dispersion_pool_by=None, log_concentration_loc=0, log_concentration_scale=1)`, whose log-concentration is
  one per series, or one per group of a `hierarchy.Level` when `dispersion_pool_by` is set. `Normal` and `StudentT`
  also draw additive JAX noise with `noise(key, params, shape)` (the `RealObsFamily` protocol). A `gate` (`0` where
  the mean is structurally zero, e.g. no listed price or a closed store) multiplies the mean and adds `GATE_FLOOR`,
  so a gated step contributes the likelihood of a zero under the floored mean (`gate_mean`); this differs from the
  NaN mask of `y`, which skips a missing step.
- `DLT(..., obs=Normal())` takes an observation family; `noise_dist="student_t"` is now shorthand for
  `StudentT(min_nu, max_nu)`, with posteriors and forecasts bitwise identical to before. `DLT` accepts only families
  with real support and raises `ValueError` at construction for `NegBin2()` or `Poisson()`. `dlt_model`,
  `make_inference`, `generate_dlt_components` and `generate_noise_components` take an optional `obs` as well, and
  `obs_from_noise_dist` maps a `noise_dist` name to its family.
- `bunobee.models.blocks`, NumPyro building blocks for pooled models of many count series (#180), bunobee's own
  versions of ideas from Juan Orduz's hierarchical M5 state space notebook. `Horizon(n_obs, future)` is the
  train / forecast split; `block_walk(name, scale, horizon, block_len, n_blocks)` is a random walk over blocks of days
  that is zero on the last training block and takes one more step for the forecast block; `pooled_effect(name, index,
  n_levels, group=None, scale=0.3, deviation_scale=None)` is a zero-sum categorical effect (weekday, day of month)
  shared by a group, with an optional zero-sum deviation per series, or one per series with `group=None`;
  `group_shocks(name, scale, horizon, groups, period=7)` are daily shocks shared by a group, zero-sum within each
  period ending at the origin and drawn fresh over the forecast; and `origin_level(y, gate, days=28,
  fallback_days=None, floor=0.05)` is the log mean over a series' recent listed days, falling back to a longer window
  and then to `log(floor)`. Groups are an index array or a `hierarchy.Level`; each block names its sites
  `"<name>/<site>"` under `numpyro.handlers.scope`, so two uses never clash, and takes the model's series plate as
  `series=` so an `SVI(subsample=k)` guide subsamples its per-series sites.
- Inference is now a swappable part of the model classes (#179). `bunobee.models.inference` has `NUTS(num_warmup,
  num_samples, num_chains, ...)`, which is what `fit` ran before; `SVI(guide="normal", subsample=None, steps,
  peak_lr, clip_norm, num_draws)`, an `AutoNormal` guide trained by Adam on a one-cycle schedule with gradients clipped
  to a global norm and then sampled; and `MAP(steps, ...)`, SVI with an `AutoDelta` guide and one draw. Pass one as
  `SSP(..., inference=SVI())` or `DLT(..., inference=MAP())`; the default `NUTS()` gives the same posterior as before
  bit for bit, and `fit(mcmc_args=...)` still works on top of it. The posterior keeps its `(chain, draw)` dims under
  every method (SVI and MAP draws are one chain), `idata_.attrs["inference"]` names the method, and an SVI fit keeps
  `guide_`, `params_` and `losses_`. Each model declares the methods it accepts (`Forecaster.inference_methods`), so
  an unsupported one raises `ValueError` at construction. `SVI(subsample=k)` fits `k` series per step from the
  model's `Forecaster.series_plate`; `SSP` and `DLT` have none (the SSP filter runs over all its series jointly), so
  they take SVI and MAP without `subsample`. SVI and MAP need the `optim` extra.
- `bunobee.hierarchy` for forecast distributions at every level of a hierarchy (#178). `Hierarchy.from_frame(meta,
  levels={"store": ["store_id"], "group": ["store_id", "dept_id"]})` builds named `Level`s (a series → group index and
  the group labels) from a per-series table; a level with no keys is the total. `aggregate_draws(draws, hierarchy,
  level=None)` sums `(sample, time, series)` draws over each level's groups to `(sample, time, group)`, keeping the
  correlation the draws carry between series; it takes an array or the dataset `SSP.predict` returns as it is.
  `draw_quantiles(draws, quantiles)` takes quantiles over `sample`. All four are exported from `bunobee`.
- Model classes with a shared `fit` / `predict` shape. `bunobee.models.base.Forecaster` is the base: it runs NUTS on
  the subclass's NumPyro model, keeps the posterior on `idata_` and the sampler on `mcmc_`, and raises
  `NotFittedError` before a fit. The filters and the DLT recursion stay plain JAX functions; the classes only call
  them, and every existing function stays public and unchanged.
  - `bunobee.models.ssp.SSP(prior, filter="ekf" | "linear", exponent=..., sigma_h_prior=...)` packages the
    multi-series NUTS model the `ssp_04` to `ssp_06` notebooks wrote by hand: `sigma_h = sigma_h_raw * sdy` per
    series, `sigma_q` from the prior's Beta or truncated-normal block (per state, or compressed to
    `[first state, shared]`), and the filter's log likelihood, with the `a_obs` / `P_obs` anchors fused in. Under
    `"ekf"` the natural-scale prior goes through `transform_to_ekf_st` for you. The filter name also fixes the
    `forecast_ssp` link, so a posterior can't be forecast under the wrong positivity mechanism. `fit(y, Z)` takes a
    `(n_steps, n_series)` panel or one 1-D series, treats NaN in `y` as missing (predict-only steps), and stores
    `at`, `at_nat` (EKF), `mu`, `sigma_h`, `sigma_q` with the labels from the prior; `predict(Z_future)` calls
    `forecast_ssp`.
  - `bunobee.models.dlt.DLT(lev_sm, slp_sm, theta, ...)`: `fit` gives the same `idata` as `run_dlt_model`, and
    `predict` calls `make_inference` with the fitted `lev_sm` / `slp_sm` / `theta`, so the forecast can't use different
    smoothing values from the fit. `run_dlt_model` now shares its input-building and posterior-packaging steps with
    `DLT`. `predict` returns the `SSP.predict` layout; see Changed.
- `plot_states` draws the disclosure uncertainty: each prior anchor gets a whisker spanning `N(a_obs, P_obs)` at the
  same `ci` levels as the posterior ribbons (±1.645 sd for the default 90%), so prior and posterior widths compare
  directly; dense disclosure windows merge into a band. `anchor_ci=False` keeps the old markers-only look. The legend
  now gathers entries from every panel, so anchors that sit only on later states are listed.
- `anchor_color`, `ribbon_alpha` and `anchor_alpha` on `plot_states` — the anchor colour (default `"crimson"`) and
  the opacity of the posterior ribbons (`0.25`) and anchor whiskers (`0.45`). The defaults keep the current look; an
  alpha outside `[0, 1]` raises `ValueError`. The CI level stays one shared `ci` for ribbons and anchors.
- `T` argument on `kalman_filter_1d_st` — an optional `(n_states, n_states)` transition matrix, so the predict
  step is `a ← T a`, `P ← T P Tᵀ + diag(σ_q²)` and a state can decay (e.g. an AR(1) deviation with `T[i, i] = φ`).
  The log-likelihood is differentiable in `T`, so a NumPyro model can fit its entries. The default `None` leaves
  every output bitwise unchanged.
- `kalman_rts_smoother_1d_st` in `bunobee.models.ssp.kalman_1d_st` — an RTS smoother for the same model, taking the
  filter's arguments (`T`, `mask`, fusion and positivity included) and returning the smoothed state means and full
  covariances over the fitted steps.
- `to_units` and `quantile` on the `Transform`s (`LogTransform`, `PowerTransform`) and
  `forecast_gaussian_map_batch` in `bunobee.models.ssp.map_fit` — map the Gaussian forecast of a MAP-fitted
  SSP to its exact quantiles in units, floored at 0, instead of a point forecast. `predict_map_batch` is
  unchanged.
- `load_m5_aggregate()` returns more columns alongside `date`, `series_id` and `sales`, so a notebook can use them
  without the raw M5 download: the calendar covariates (`annual_sin_1`, `annual_cos_1`,
  `event_name_1`, `event_name_2`, `month_of_year`, `day_of_month`) and a fixed-basket `price_index`, which
  `playground/m5_prototype/m5_make_accuracy_fixture.py` defines. `sales` is unchanged.
- `fixed_states` argument on `fit_map` and `fit_map_batch` — a boolean mask of states whose drift is
  0, for covariates with fixed coefficients. A drift no state uses has no term in the loss. The default `None` leaves
  the fit unchanged.
- `fourier` argument on `build_forecast_design` — continues Fourier columns, as built by `make_fourier_series`, past
  the training window. The block's width and training rows are validated as a `periodic` block's are.
- `plot_prior_cross_sections` in `bunobee.models.ssp` — one state's Gaussian marginals at chosen timesteps as bell
  curves, overlaying several priors in each panel.
- `get_coef_sign_fraction` in `bunobee.models.dlt` — per-regressor fraction of posterior coefficient samples
  above (`frac_pos`) and below (`frac_neg`) zero, pooled over chains.
- `get_regression_summary` in `bunobee.models.dlt` — one row per regressor with `coef_p50`, a credible interval
  (`lower` / `upper`, default `coef_p05` / `coef_p95`), the sign fractions and, given the `RegressionScheme`,
  its `sign`, `loc_prior` and `scale_prior`.
- `get_forecast_decomposition` in `bunobee.models.dlt` — splits a `make_inference` forecast into `trend`, each
  regressor (or a named group of regressors via `groups`, e.g. weekday dummies as `seasonality`), the total
  `regression` and `yhat`, with the median and a credible interval per component and time step.
- `pos_coef_sum_scale` argument on `run_dlt_model` (and `dlt_model`) — a `HalfNormal` constraint on the sum of the
  positive (`"+"`) coefficients, added as a `pos_coef_sum` factor on top of their own scheme priors. It applies a
  total scale constraint (e.g. on marketing spend channels) in one fit instead of a fit-then-refit with
  `scale_prior_i = total * coef_i / sum(coef)`. A non-positive value, or one without any `"+"` regressor, raises
  `ValueError`; the default `None` leaves the model unchanged.
- `noise_dist` argument on `run_dlt_model` (and `dlt_model`) — `"student_t"` swaps the Normal likelihood for a
  Student-t one whose degrees of freedom `nu` are sampled from `Uniform(min_nu, max_nu)` (default 5 to 40). The
  posterior `nu` is returned in `idata`, and `make_inference` / `generate_noise_components` then draw Student-t
  forecast noise. An unknown `noise_dist`, or bounds outside `0 < min_nu < max_nu`, raise `ValueError`; the default
  `"normal"` leaves the model unchanged.

### Changed

- **Breaking (since 0.0.7.dev2):** `SSP` takes its filter as an object, `SSP(prior, filter=EKF(exponent=k,
  match=m))` (the default `EKF()`) or `SSP(prior, filter=Linear())` (#214). The model moves the prior with the
  filter's `prepare`, builds a `StateSpace` from each draw, runs the filter's `filter` as the likelihood and its
  `natural` for `at_nat` / `mu`, calls its `check` once per `fit` before inference, and `predict` calls its
  `forecast`. Any object with the members of `Filter` works, with no base class. Fits and forecasts are those of
  `filter="ekf", exponent=k` and `filter="linear"` at the same seeds, draw for draw. `idata_.attrs["filter"]` is the
  filter's class name (`"EKF"`, `"Linear"`) instead of its kernel's, and `exponent` is recorded only for a filter
  that has one, so no longer under `Linear`. A full `(state, state_dual)` `P0` with non-zero off-diagonal entries
  raises `ValueError`: the state space holds one variance per state. The names `"ekf"` / `"linear"` raise
  `TypeError`.
- **Breaking (since 0.0.7.dev2):** `DLT.predict(horizon=h, covariates_future=<h rows>)` takes the forecast steps only,
  as `SSP.predict` and `HierarchicalCount.predict` do (#209). Its `end_step` (the total number of steps) and
  `covariates_df` (the covariates of every step, the training ones included) are gone: the training covariates are
  kept from `fit` and put in front of `covariates_future`, whose regressor columns are picked by name. `horizon`
  defaults to `len(covariates_future)` and is required without covariates; `horizon=0` with `in_sample=True` gives
  the in-sample fit alone. `conditional_response` covers the forecast steps only, `(horizon,)`. With the same seed
  the forecast is `predict(end_step=T + h)`'s draw for draw. The functions (`make_inference`, ...) keep their
  arguments.
- **Breaking (since 0.0.7.dev2):** every forecast's `time` coordinate counts steps from the training start, whichever
  model made it (#208). After `T` training steps, an `h`-step forecast of `SSP`, `DLT` or `HierarchicalCount` has
  `time` `T .. T+h-1` instead of `0 .. h-1`, and `DLT.predict(..., in_sample=True)` has `0 .. T+h-1`. A new
  boolean `in_sample` coordinate along `time` is `True` on the training steps, so an in-sample fit lines up with a
  forecast, and two models' forecasts with each other, by their labels. `aggregate_draws`, `draw_quantiles`,
  `reorder_draws` and `SeedEnsemble` keep both coordinates. `Forecaster.n_train_` is the number of training steps of
  the last fit, and a subclass passes it to `_fit(..., n_train=)` and labels its forecast with `_with_time`. The
  functions `forecast_ssp` and `make_inference` keep their own `time` labels.
- `block_walk` takes one future step per block of the horizon, `ceil(future / block_len)` of them, each moving on
  from the one before (#193). The forecast of `HierarchicalCount` with a `BlockWalk` level therefore spreads out with
  the horizon: a 56-day forecast of 28-day blocks has two steps, the second block twice the walk's variance of the
  first. `block_index` numbers the forecast blocks `n_blocks`, `n_blocks + 1`, … instead of putting every forecast
  day in block `n_blocks`. A horizon of at most one block keeps the sites, shapes and draws of before at the same
  seed.
- **Breaking (since 0.0.7.dev2):** `DLT.predict` returns the layout of `SSP.predict` (#183): `forecast_samples` and
  `mu_samples` (plus `eps_samples` with `noise_embed`) with dims `(sample, time, series)` over the horizon only, with
  a `series` dim of size 1 and `time` counted from 0 at the first step after the train end. So `aggregate_draws` and
  model comparisons take a DLT forecast as they take an SSP one. The values are the horizon of `make_inference`
  with the same seed; `mu_samples` is the untransformed trend plus regression. `predict(..., in_sample=True)` keeps
  the training steps in front, and a total that does not go past the train end raises `ValueError` without it.
  `make_inference` keeps its signature and `(sample, time)` layout, and still gives the trend and regression
  components.
- **Breaking:** the MAP fitters and the target transforms left the M5 package and lost their M5 names. Update imports
  and calls as follows:

  | Before (`0.0.6`) | Now |
  |---|---|
  | `bunobee.models.m5.transforms` | `bunobee.target_transforms` |
  | `bunobee.models.m5.m5_ssp_optim` | `bunobee.models.ssp.map_fit` |
  | `fit_one_series_opt`, `predict_one_series_opt` | `fit_map`, `predict_map` |
  | `fit_batch_series_opt`, `predict_batch_series_opt` | `fit_map_batch`, `predict_map_batch` |
  | `forecast_gaussian_batch_series_opt` | `forecast_gaussian_map_batch` |
  | the `sales` and `sales_matrix` arguments | `values` |
  | the `sales_max` parameter of `PowerTransform` | `max_value` |
  | the `m5` extra | the `optim` extra |

  Behavior is unchanged. The transforms are documented as written for non-negative series. `LogTransform`'s floor is
  in the units of the data.
- No unit test reads the raw M5 files any more. The test that rebuilt the packaged aggregate panel from them is now
  `playground/m5_prototype/m5_make_accuracy_fixture.py --check`; the pinned digest of the committed panel is still
  tested.

### Removed

- `SSP`'s `exponent` and `match` arguments (now `EKF`'s), its `filter_spec` attribute, and `FILTERS`, `FilterSpec`,
  `SspFilter` and `SspForecast` from `bunobee.models.ssp` (#214): a filter of your own implements `Filter` instead.
- `bunobee.models.m5.m5_ssp_mcmc` (the single-series NUTS fit and its predictor) and `bunobee.models.m5.m5_ssp_reg`
  (`SspReg`, the NUTS regression with a static `X beta`). The comparison of M5 models, its scoring and submission
  scripts, and the research notebooks `ssp_12` and `ssp_13` moved out of this repository. What stays under
  `playground/m5_prototype/` is the packaged aggregate panel, the script that rebuilds it and two notebooks that use it.

### Fixed

- `fit_map` and `fit_map_batch` no longer add the prior of the shared drift to the loss of a one-state
  design, which has no shared drift. The term changed which step's parameters were kept. Designs with two or more
  states are unchanged.

## [v0.0.6] - 2026-10-30

Makes the DLT hyper-parameter tuner usable downstream (regressors, a configurable search space, a documented
WBIC approximation), adds conditional DLT forecasts, pluggable target transforms and sigma priors for the M5
MAP fitters, and `make_periodic_dummies`.

### Added

- `search_space` argument on `hyper_tuning_dlt_with_wbic` — `{name: (low, high)}` or `{name: (low, high, prior)}`
  with prior `"log-uniform"` or `"uniform"`. A name left out keeps its default range and prior, as does a prior
  left out (`lev_sm` and `slp_sm` log-uniform, `theta` uniform); an unknown name raises `ValueError`. With no
  search space the tuner searches the same space as before. The defaults are in `DEFAULT_SEARCH_SPACE`, and
  `resolve_search_space` merges a search space into them.

- `conditional_response` argument on DLT `make_inference` — actuals past the train end update the latent
  level and slope (NaN entries are forecast as usual); length and shape are validated.
- `tune` optional-dependency extra — `pip install bunobee[tune]` installs `scikit-optimize` for
  `hyper_tuning_dlt_with_wbic`.
- `make_periodic_dummies` in `bunobee.regression` — periodic dummy design matrix with a `phase` argument
  (the cycle position of step 0, e.g. the first day's weekday) and an `intercept` flag that prepends a
  column of ones. `build_forecast_design`, the M5 NUTS fit and the M5 run script all build their weekly
  dummies with it.
- `bunobee.models.m5.transforms` — a `Transform` protocol for the target of the M5 MAP fitters (`fit`
  per-series parameters on the fit days, `forward`, and `inverse` with the back-transform bias correction)
  and `LogTransform`, the previously hard-coded `log(max(sales, 0.1) / mean)` target. `fit_one_series_opt`
  and `fit_batch_series_opt` take a `transform` argument (default `LogTransform()`) and return its
  parameters and the transform; the MAP predictors invert the fit's transform. Forecasts are unchanged.
- `PowerTransform` in `bunobee.models.m5.transforms` — a Box-Cox or Yeo-Johnson target with λ fitted per
  series by scikit-learn's `PowerTransformer` on `max(sales, floor) + shift`, bounded to [−1, 2] by default,
  and standardised. Its inverse is the mean of the sales a Gaussian forecast implies, censored to the series'
  range from 0 to its largest fit-day sales, so forecasts are never negative.
- `SIGMA_H_BOUNDS` and `SIGMA_Q_BOUNDS` in `bunobee.models.m5.m5_ssp_optim` — the bounds of the uniform
  priors on the noise and the drifts of the MAP fitters, which use them. Their values are unchanged.
- `SigmaPrior` in `bunobee.models.m5.m5_ssp_optim` — the prior of a sigma of the MAP fitters: uniform (bounded),
  half-normal or log-normal. `fit_one_series_opt` and `fit_batch_series_opt` take `sigma_h_prior` and
  `sigma_q_prior` arguments, by default `SIGMA_H_PRIOR` = U(0.1, 0.5) and `SIGMA_Q_PRIOR` = U(0.01, 0.1), the
  previous priors, and start each sigma at its prior's mean (the previous midpoints for the defaults).
  `fit_one_series_opt` also returns `final_loss`, the loss of the returned parameters.

### Changed

- The `m5` extra installs `scikit-learn`, which `PowerTransform` fits with. It used to arrive only through
  `scikit-optimize`.
- `hyper_tuning_dlt_with_wbic` takes `y` plus optional `regression_scheme`, `covariates_df` and
  `mcmc_run_args` instead of a `data` dict, so models with regressors can be tuned. It returns a dict of
  the tuned `lev_sm`, `slp_sm` and `theta`, with the raw `skopt` result under `result`, and logs through
  the `bunobee` logger instead of printing.
- `hyper_tune` and the README document that the tuner's score samples the ordinary posterior, not the
  posterior tempered at `beta = 1 / log(n)`, so it is an approximation of WBIC used to rank candidates. A true
  tempered WBIC is tracked in [#135](https://github.com/edwinnglabs/bunobee/issues/135).

### Deprecated

- `make_peridoic_dummies` — misspelled name, kept as an alias of `make_periodic_dummies` that emits a
  `DeprecationWarning`.

### Fixed

- `fit_batch_series_opt` returns the parameters that achieved its best loss. It kept the parameters one Adam step
  after them, so a sigma its uniform prior's bound held came back just past the bound (e.g. `sigma_h` 0.5085
  under U(0.1, 0.5)). `fit_one_series_opt` returned the parameters after its last step, whose loss it never
  computed; it now returns those of its lowest loss too. The returned sigmas lie inside their prior's bounds.
  This changes the M5 forecasts slightly, as the capped `sigma_h` and its lognormal correction shrink: `ssp_dow`'s
  validation WRMSSE moves from 0.93487 to 0.94808 on the 3,000-series sample and from 1.08136 to 1.10175 on
  the full run.
- `hyper_tuning_dlt_with_wbic` runs again: it called `run_dlt_model` with arguments that no longer exist
  and raised a `TypeError`.
- DLT `make_inference` documents that with `noise_embed=False` (the default) the forecast band reflects
  only state-propagated uncertainty, zero at the first step, and is narrower than the predictive
  distribution of `y`; set `noise_embed=True` for intervals that cover future observations. New tests
  confirm the forecast uses no state past the train end.

## [v0.0.5] - 2026-10-01

Adds SSP forecasting, prior fusion and smoothed prior extension, and a packaged M5 dataset
with forecast-accuracy guards.

### Added

- `forecast_ssp` — multi-series SSP predictive draws from a fitted posterior. Launches from
  the last filtered state, propagates a driftless random walk forward, and returns
  `forecast_samples` / `mu_samples` (and `eps_samples` with `noise_embed`) over
  `(sample, time, series)`. `method="filter"` propagates the future state through the filter
  itself, so missing future observations become pure predict steps.
- `build_forecast_design` — continues a training design matrix past the end of the sample,
  producing the `Z_future` array `forecast_ssp` consumes.
- `mask` argument on `kalman_filter_1d_st` and `kalman_filter_1d_ekf_st` — an opt-in
  predict-only step wherever an observation is missing. `log_p` scores only observed entries;
  `mask=None` (the default) leaves outputs bitwise identical.
- `plot_prior_density` — per-state density panel for SSP priors.
- `bunobee.datasets` with `load_m5_aggregate()` — the aggregated M5 panel shipped as package
  data.
- Forecast-accuracy guards on the M5 aggregate for the SSP and DLT forecast paths, gated
  behind a registered `slow` pytest marker.
- Packaging CI (build, `twine check`, clean-venv install) and a version-driven publish
  workflow: `.devN` / pre-release versions go to Test PyPI, final versions to PyPI after
  approval. See `RELEASE.md`.
- README rewritten as the PyPI landing page, with an SSP forecast quickstart; new SSP
  notebooks covering forecasting, `combine_states_priors` and multi-anchor prior extension.
- PEP 561 `py.typed` marker so downstream type checkers honor the package's type hints.
- `extend_states_prior_smoothed` — exact KF-forward + RTS-backward anchor extension that
  fuses every anchor per state, for multi-anchor channels the nearest-anchor heuristic only
  approximates. Seeds the leading (pre-series) state with true zero precision (`P0 = inf`),
  the same "no information" encoding `P_obs` already uses, rather than a large-but-finite
  proxy; `kalman_filter_1d` and `kalman_rts_smoother_1d` handle that literal `inf` exactly, so
  the result is correct at JAX's actual default precision (float32), not only under
  `jax_enable_x64=True`.
- `combine_states_priors` — closed-form inverse-variance fusion of two independent states
  priors over the same `time` / `state` grid, returning a validated `SspPrior`. Precision
  adds, so `N(a, P)` fused with itself is `N(a, P/2)` and a tight prior dominates a loose
  one. `P_obs = inf` is zero precision and drops out; a step undisclosed on both sides stays
  undisclosed rather than going `NaN`. Mismatched coords, mismatched `positivity`, and a
  full-covariance `P0` raise rather than aligning or guessing; non-moment variables and
  attrs (`sdy`, the `sigma_q` block, ...) are taken from the left operand. Fusion assumes
  the two priors carry disjoint evidence, and is a product of densities, not a mixture.

### Changed

- `SspPrior` is now load-bearing across the SSP prior API. `extend_states_prior_nearest` and
  `extend_states_prior_smoothed` return an `SspPrior` instead of a bare `xr.Dataset` (values
  unchanged), and `validate_prior`, `disclosed_idx`, `transform_to_ekf`, and
  `transform_to_ekf_st` accept an `SspPrior` and an `xr.Dataset` interchangeably. The a-space
  transform outputs stay plain `xr.Dataset`s, as does `construct_states_prior`.
- `SspPrior.__contains__` now delegates to the wrapped dataset, so `"time" in prior` matches
  `"time" in prior.dataset` for coordinates as well as data vars (it previously fell back to
  iteration, which yields data-var names only). Added `SspPrior.from_dataset` /
  `SspPrior.to_dataset`, and documented the wrapper's two limits: `xr.merge` rejects it, and no
  xarray operation preserves it — the invariant holds at function boundaries only.
- Renamed `extend_states_prior` to `extend_states_prior_nearest` so the nearest-anchor
  heuristic and the new `extend_states_prior_smoothed` are self-describing.
- Both prior extensions now extend one step backward to `t = -1` and emit the initial-state
  moments `a0` / `P0` over dims `(state,)`, so their output satisfies the complete-prior
  contract and can be promoted to an `SspPrior`. The `(time, state)` rectangle keeps its
  shape. Unanchored states get `a0 = 0`, `P0 = inf`. The derived moments are a placeholder,
  so an `a0` / `P0` already present on the input is preserved rather than overwritten — pass
  `overwrite_init=True` to let the placeholder win instead.
- The M5 prediction path now runs on the shared SSP forecast core.

### Fixed

- `extend_states_prior_smoothed` no longer collapses pre-first-anchor variances toward zero
  under float32 (JAX's default precision); see the `P0 = inf` seeding under Added.
- The positivity mask is now disambiguated between the EKF and linear filters.
- Extending a states prior preserves an `a0` / `P0` already present on the input.

## [v0.0.4]

First public release on PyPI. `bunobee` is a time-series forecasting engine built on JAX
and NumPyro. Versions `0.0.1`–`0.0.3` were internal / Test PyPI pre-releases, so this entry
consolidates the state-space (SSP) engine work that landed across them.

### Added

- `SspPrior` dataclass for structured, validated SSP prior specification.
- `extend_states_prior` for two-sided random-walk anchor extension of state priors.
- `notebook` optional-dependency extra — `pip install bunobee[notebook]` (houses `ipywidgets`).
- Package metadata: project URLs, trove classifiers, and keywords.
- Unit-test coverage for the SSP Kalman filters; CI running `pytest` + `black`.
- Trusted-publishing (OIDC) GitHub Actions workflow to publish releases to PyPI.

### Changed

- Standardized prior/posterior naming on the arviz convention.
- Hardened the SSP time-point prior contract and renamed the positivity handling for clarity.
- Declared the license as SPDX `MIT`.

### Removed

- Unused `setuptools-scm` from build requirements.

[Unreleased]: https://github.com/edwinnglabs/bunobee/compare/v0.0.6...HEAD
[v0.0.6]: https://github.com/edwinnglabs/bunobee/compare/v0.0.5...v0.0.6
[v0.0.5]: https://github.com/edwinnglabs/bunobee/compare/v0.0.4...v0.0.5
[v0.0.4]: https://github.com/edwinnglabs/bunobee/releases/tag/v0.0.4
