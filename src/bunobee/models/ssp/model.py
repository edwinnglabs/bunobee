"""The multi-series state-space model behind ``fit`` / ``predict``.

:class:`SSP` packages the NumPyro model the ``ssp_04`` to ``ssp_06`` prototypes wrote by hand: a shared latent state
run by a :class:`~bunobee.models.ssp.filters.Filter`, with the filter's log likelihood as the likelihood, and priors
on the observation noise ``sigma_h`` and the process noise ``sigma_q``. The prior is the natural-scale SSP prior
(:class:`~bunobee.models.ssp.prior.SspPrior` or a bare ``xr.Dataset``).

The filter is an object, ``SSP(prior, filter=EKF(exponent=1.0))``, and it owns everything that has to agree with
it: :meth:`~bunobee.models.ssp.filters.Filter.prepare` moves the prior to the filter's scale,
:meth:`~bunobee.models.ssp.filters.Filter.filter` runs on the
:class:`~bunobee.models.ssp.state_space.StateSpace` the model builds at each draw,
:meth:`~bunobee.models.ssp.filters.Filter.natural` maps the states to the natural scale, and :meth:`SSP.predict`
calls :meth:`~bunobee.models.ssp.filters.Filter.forecast`. So a posterior is always forecast under the dynamics and
positivity mechanism it was fitted with. The built-in filters are
:class:`~bunobee.models.ssp.filters.EKF` (the default) and :class:`~bunobee.models.ssp.filters.Linear`; a filter of
your own needs only the attributes and methods of :class:`~bunobee.models.ssp.filters.Filter`, no base class.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import xarray as xr
from numpyro import distributions as dist

from bunobee.models.base import TIME_DIM, Forecaster
from bunobee.models.inference import MAP, NUTS, SVI, Inference
from bunobee.models.ssp.filters import EKF, Filter
from bunobee.models.ssp.posterior import posterior_to_xarray
from bunobee.models.ssp.prior import SspPrior
from bunobee.models.ssp.state_space import StateSpace
from bunobee.models.ssp.transforms import _unwrap, validate_prior
from bunobee.utils import flatten_front_dim

#: The attributes and methods :class:`SSP` needs from its filter; see :class:`~bunobee.models.ssp.filters.Filter`.
_FILTER_MEMBERS = ("link", "check", "prepare", "filter", "smooth", "natural", "forecast")


#: The variables and dims of a forecast that ``predict(in_sample=True)`` puts the training steps in front of.
_FORECAST_VARS = ("forecast_samples", "mu_samples", "eps_samples")
_FORECAST_DIMS = ("sample", TIME_DIM, "series")

#: Posterior draws smoothed at once by ``predict(in_sample=True)``; each holds ``(T, S, S)`` covariances.
_SMOOTH_BATCH = 50

#: The posterior dim of a compressed ``(2,)`` ``sigma_q_raw``: the first state's drift, then the shared one.
SIGMA_Q_GROUP_DIM = "sigma_q_group"

#: The variables each ``sigma_q`` family reads from the prior, optional ones included.
_SIGMA_Q_VARS: dict[str, tuple[str, ...]] = {
    "beta": ("sigma_q_alpha_prior", "sigma_q_beta_prior", "sigma_q_scale_prior"),
    "truncated_normal": ("sigma_q_loc_prior", "sigma_q_scale_prior", "sigma_q_low_prior", "sigma_q_high_prior"),
}


class SSP(Forecaster):
    """Multi-series state-space model: a shared latent state, one Kalman filter, fitted by NUTS, SVI or MAP.

    The model, for ``n_series`` series sharing ``n_states`` states::

        a_t     = a_{t-1} + eta_t                    eta_t ~ N(0, diag(sigma_q**2))
        y_{t,j} = Z_{t,j} . h(a_t) + eps_{t,j}       eps_{t,j} ~ N(0, sigma_h[j]**2)
        sigma_h = sigma_h_raw * sdy                  sigma_h_raw[j] ~ sigma_h_prior
        sigma_q ~ the prior's sigma_q block

    ``h`` is the filter's :meth:`~bunobee.models.ssp.filters.Filter.natural`: ``exp(exponent * a)`` on the
    positivity states under :class:`~bunobee.models.ssp.filters.EKF`, the identity under
    :class:`~bunobee.models.ssp.filters.Linear`, which floors the positivity states instead. The prior's disclosed
    states ``a_obs`` / ``P_obs`` (``P_obs = inf`` where nothing is disclosed) are fused into the state at each step.

    Parameters
    ----------
    prior : SspPrior | xr.Dataset
        Natural-scale SSP prior: ``a0``, ``P0``, ``positivity``, the ``sigma_q`` block of its
        ``attrs["sigma_q_family"]`` (see :func:`~bunobee.models.ssp.transforms.validate_prior`), and optionally
        ``a_obs`` / ``P_obs`` over ``(time, state)`` and ``sdy`` over ``(series,)``. ``P0`` is diagonal: a
        ``(state,)`` variance per state, or a ``(state, state_dual)`` matrix that is zero off the diagonal. The
        ``sigma_q`` block is per state, ``(n_states,)``, or compressed, ``(2,)``: the first state's drift and one
        drift the other states share. The filter's :meth:`~bunobee.models.ssp.filters.Filter.prepare` moves the prior
        to its scale; :class:`~bunobee.models.ssp.filters.EKF` moves it to a-space with
        :func:`~bunobee.models.ssp.transforms.transform_to_ekf_st`, so a positivity state's ``a0`` must be positive.
    filter : Filter | None
        The filter, by default ``EKF()``: :class:`~bunobee.models.ssp.filters.EKF`,
        :class:`~bunobee.models.ssp.filters.Linear`, or any object with the attributes and methods of
        :class:`~bunobee.models.ssp.filters.Filter`. Its :meth:`~bunobee.models.ssp.filters.Filter.check` runs once
        per :meth:`fit`, before inference, on the fit's state space with ``sigma_h = sdy`` and ``sigma_q`` the
        prior's ``sigma_q_scale_prior``.
    sigma_h_prior : numpyro.distributions.Distribution | None
        Prior of each series' ``sigma_h / sdy``, by default ``Beta(2, 10)``. ``sdy`` is the prior's ``sdy`` when
        it has one, else the standard deviation of each series of ``y``, ignoring NaN.
    inference : NUTS | SVI | MAP | None
        How :meth:`fit` fits the model, by default ``NUTS()``; see :mod:`bunobee.models.inference`. The filter
        runs over all the series jointly, so ``SVI`` and ``MAP`` must leave ``subsample=None``.

    Attributes
    ----------
    filter : Filter
        The filter the model fits and forecasts with.
    filter_prior : xr.Dataset
        The prior on the filter's scale, ``filter.prepare(prior)``: ``prior`` itself under ``Linear()``, its a-space
        transform under ``EKF()``.

    Raises
    ------
    TypeError
        If ``filter`` lacks an attribute or method of :class:`~bunobee.models.ssp.filters.Filter`, e.g. a filter name
        such as ``"ekf"``.
    ValueError
        If the prior, or the filter's prepared prior, has a full ``P0`` with non-zero off-diagonal entries: the
        :class:`~bunobee.models.ssp.state_space.StateSpace` the filter runs on holds one variance per state.

    Examples
    --------
    >>> model = SSP(prior, filter=EKF(exponent=1.0))  # doctest: +SKIP
    >>> model.fit(y, Z, mcmc_args={"num_warmup": 200, "num_samples": 200})  # doctest: +SKIP
    >>> forecast = model.predict(Z_future, noise_embed=True)  # doctest: +SKIP
    >>> with_fit = model.predict(Z_future, noise_embed=True, in_sample=True)  # training steps first  # doctest: +SKIP
    >>> SSP(prior, filter=Linear(), inference=SVI(steps=3000)).fit(y, Z).predict(Z_future)  # doctest: +SKIP
    >>> plot_states(model.idata_, dates, state_labels, states_key="at_nat")  # doctest: +SKIP
    """

    #: The filter needs every series at every step, so the series plate is not subsampled.
    inference_methods = (NUTS, SVI, MAP)

    def __init__(
        self,
        prior: SspPrior | xr.Dataset,
        *,
        filter: Filter | None = None,
        sigma_h_prior: dist.Distribution | None = None,
        inference: Inference | None = None,
    ) -> None:
        super().__init__(inference)
        self.filter = _check_filter(EKF() if filter is None else filter)
        prior_ds = _unwrap(prior)
        validate_prior(prior_ds, require_init=True, require_sigma_q=True)
        _diagonal_P0(prior_ds, "the prior")

        self.prior = prior_ds
        self.sigma_h_prior = dist.Beta(2.0, 10.0) if sigma_h_prior is None else sigma_h_prior
        self.sigma_q_family = str(prior_ds.attrs.get("sigma_q_family", "truncated_normal"))
        self.filter_prior = _unwrap(self.filter.prepare(prior_ds))
        self._P0 = _diagonal_P0(self.filter_prior, f"the prior {type(self.filter).__name__}.prepare returned")
        self._sigma_q_prior_dim = _check_sigma_q_block(self.filter_prior, self.sigma_q_family)
        self._single_series = False
        self._train_inputs: dict[str, Any] | None = None

    @property
    def n_states(self) -> int:
        """Number of latent states."""
        return int(self.prior.sizes["state"])

    def model(
        self,
        y: jnp.ndarray,
        Z: jnp.ndarray,
        a0: jnp.ndarray,
        P0: jnp.ndarray,
        positivity: jnp.ndarray,
        sdy: jnp.ndarray,
        sigma_q_params: Mapping[str, jnp.ndarray],
        a_obs: jnp.ndarray | None = None,
        P_obs: jnp.ndarray | None = None,
        mask: jnp.ndarray | None = None,
    ) -> None:
        """The NumPyro model. Sampled sites: ``sigma_h_raw`` and ``sigma_q_raw``; the rest is deterministic.

        ``P0`` is the diagonal ``(state,)`` of the filter-scale prior's. The model builds a
        :class:`~bunobee.models.ssp.state_space.StateSpace` from the draw and runs the filter's
        :meth:`~bunobee.models.ssp.filters.Filter.filter` on it as the likelihood.

        Deterministic sites: ``sigma_h`` ``(series,)``, ``sigma_q`` ``(state,)``, ``at`` ``(time, state)``, ``mu``
        ``(time, series)`` and, unless the filter's ``link`` is ``"identity"`` (natural-scale states), ``at_nat``,
        the states on the natural scale.
        """
        n_states = a0.shape[0]
        with numpyro.plate("series", y.shape[1]):
            sigma_h_raw = numpyro.sample("sigma_h_raw", self.sigma_h_prior)
        sigma_h = numpyro.deterministic("sigma_h", sigma_h_raw * sdy)
        sigma_q = numpyro.deterministic("sigma_q", _expand_sigma_q(self._sample_sigma_q(sigma_q_params), n_states))

        ss = StateSpace(
            a0=a0, P0=P0, Z=Z, sigma_h=sigma_h, sigma_q=sigma_q, positivity=positivity, a_obs=a_obs, P_obs=P_obs
        )
        lp, at, *_ = self.filter.filter(ss, y, mask)
        numpyro.factor("lp", lp)
        numpyro.deterministic("at", at)
        at_nat = self.filter.natural(at, positivity)
        if self.filter.link != "identity":
            numpyro.deterministic("at_nat", at_nat)
        numpyro.deterministic("mu", jnp.einsum("tjs,ts->tj", Z, at_nat))

    def _sample_sigma_q(self, params: Mapping[str, jnp.ndarray]) -> jnp.ndarray:
        if self.sigma_q_family == "beta":
            raw = numpyro.sample("sigma_q_raw", dist.Beta(params["sigma_q_alpha_prior"], params["sigma_q_beta_prior"]))
            return raw * params["sigma_q_scale_prior"]
        low = params.get("sigma_q_low_prior")
        return numpyro.sample(
            "sigma_q_raw",
            dist.TruncatedNormal(
                params["sigma_q_loc_prior"],
                params["sigma_q_scale_prior"],
                low=0.0 if low is None else low,
                high=params.get("sigma_q_high_prior"),
            ),
        )

    def fit(
        self,
        y: np.ndarray,
        Z: np.ndarray,
        *,
        mcmc_args: Mapping[str, Any] | None = None,
        seed: int = 0,
    ) -> SSP:
        """Fit the model to ``y`` with its inference method and store the posterior on ``idata_``.

        Parameters
        ----------
        y : np.ndarray
            Observations, ``(n_steps, n_series)``, or ``(n_steps,)`` for one series. NaN marks a missing entry: the
            filter makes it a predict-only step and leaves it out of the likelihood.
        Z : np.ndarray
            Design, ``(n_steps, n_series, n_states)``, or ``(n_steps, n_states)`` with a 1-D ``y``. It must be
            finite wherever ``y`` is observed.
        mcmc_args : Mapping | None
            Keyword arguments for ``numpyro.infer.MCMC`` for this fit, on top of the model's ``NUTS`` settings
            (:data:`~bunobee.models.base.DEFAULT_MCMC_ARGS` by default). Only for a model fitted by NUTS.
        seed : int
            Seed of the fit's ``jax.random.PRNGKey``, by default 0.

        Returns
        -------
        SSP
            ``self``, fitted. ``idata_`` holds every model site with dims ``(chain, draw, ...)`` (one chain under
            SVI or MAP), the ``positivity`` mask, and the attrs ``link`` (the filter's), ``filter`` (its class
            name), ``exponent`` (when the filter has one, as :class:`~bunobee.models.ssp.filters.EKF` does) and
            ``inference``.

        Raises
        ------
        ValueError
            If ``y`` and ``Z`` do not fit the prior, or the filter's
            :meth:`~bunobee.models.ssp.filters.Filter.check` rejects the fit's state space.
        """
        y, Z, single = _as_panel(y, Z, self.n_states)
        n_steps, n_series = y.shape
        if "a_obs" in self.filter_prior and self.filter_prior.sizes["time"] != n_steps:
            raise ValueError(
                f"the prior's a_obs / P_obs cover {self.filter_prior.sizes['time']} steps but y has {n_steps}"
            )
        observed = ~np.isnan(y)
        if not np.isfinite(Z[observed]).all():
            raise ValueError("Z must be finite wherever y is observed")

        fp = self.filter_prior
        inputs: dict[str, Any] = {
            "y": jnp.asarray(y),
            "Z": jnp.asarray(Z),
            "a0": jnp.asarray(fp["a0"].values),
            "P0": jnp.asarray(self._P0),
            "positivity": jnp.asarray(fp["positivity"].values, dtype=bool),
            "sdy": jnp.asarray(self._sdy(y)),
            "sigma_q_params": {
                name: jnp.asarray(fp[name].values) for name in _SIGMA_Q_VARS[self.sigma_q_family] if name in fp
            },
            "a_obs": jnp.asarray(fp["a_obs"].values) if "a_obs" in fp else None,
            "P_obs": jnp.asarray(fp["P_obs"].values) if "P_obs" in fp else None,
            # None keeps the filter bitwise identical to the unmasked one when nothing is missing.
            "mask": None if observed.all() else jnp.asarray(observed),
        }
        # The noise scales are sampled inside the model; the check sees the prior's typical ones.
        self.filter.check(
            StateSpace(
                a0=inputs["a0"],
                P0=inputs["P0"],
                Z=inputs["Z"],
                sigma_h=inputs["sdy"],
                sigma_q=_expand_sigma_q(jnp.asarray(fp["sigma_q_scale_prior"].values), self.n_states),
                positivity=inputs["positivity"],
                a_obs=inputs["a_obs"],
                P_obs=inputs["P_obs"],
            )
        )
        self._fit(
            inputs, n_train=n_steps, mcmc_args=mcmc_args, seed=seed, context={"n_steps": n_steps, "n_series": n_series}
        )
        self._single_series = single
        # The smoother of predict(in_sample=True) reruns on the fit's data under each posterior draw.
        self._train_inputs = inputs
        return self

    def _sdy(self, y: np.ndarray) -> np.ndarray:
        """The per-series scale of ``sigma_h``: the prior's ``sdy``, else the NaN-ignoring std of ``y``."""
        n_series = y.shape[1]
        if "sdy" in self.prior:
            sdy = np.asarray(self.prior["sdy"].values, dtype=float).reshape(-1)
            if sdy.shape != (n_series,):
                raise ValueError(f"the prior's sdy has shape {sdy.shape} but y has {n_series} series")
        else:
            sdy = np.nanstd(y, axis=0)
        if not (np.isfinite(sdy).all() and (sdy > 0).all()):
            raise ValueError(f"sdy must be finite and positive for every series, got {sdy}; is a series constant?")
        return sdy

    def _to_idata(self, samples, inputs, context) -> xr.Dataset:
        dims = {
            "sigma_h_raw": ["series"],
            "sigma_h": ["series"],
            "sigma_q": ["state"],
            # A compressed block gets its own dim; the prior's name for it may be "sigma_q", a variable here.
            "sigma_q_raw": ["state"] if self._sigma_q_prior_dim is None else [SIGMA_Q_GROUP_DIM],
            "at": ["time", "state"],
            "at_nat": ["time", "state"],
            "mu": ["time", "series"],
        }
        coords = {}
        for dim, size in (("time", context["n_steps"]), ("state", self.n_states), ("series", context["n_series"])):
            if dim in self.prior.coords and self.prior.sizes.get(dim) == size:
                coords[dim] = self.prior.coords[dim].values
        if self._sigma_q_prior_dim is not None and self._sigma_q_prior_dim in self.prior.coords:
            coords[SIGMA_Q_GROUP_DIM] = self.prior.coords[self._sigma_q_prior_dim].values
        idata = posterior_to_xarray(samples, dims=dims, coords=coords)
        positivity = np.asarray(self.filter_prior["positivity"].values, dtype=bool)
        attrs: dict[str, Any] = {}
        exponent = getattr(self.filter, "exponent", None)
        if exponent is not None:
            attrs["exponent"] = float(exponent)
        attrs.update(link=str(self.filter.link), filter=type(self.filter).__name__)
        return idata.assign(positivity=(("state",), positivity)).assign_attrs(attrs)

    def predict(
        self,
        Z_future: np.ndarray,
        *,
        method: str = "replay",
        noise_embed: bool = False,
        transform_callback: Callable | None = None,
        in_sample: bool = False,
        seed: int = 0,
    ) -> xr.Dataset:
        """Forecast the fitted posterior with the filter's :meth:`~bunobee.models.ssp.filters.Filter.forecast`.

        ``predict`` returns what ``filter.forecast(idata_, Z_future, method=..., noise_embed=...,
        transform_callback=..., seed=...)`` returns, with its ``time`` labelled as below. The built-in filters
        forecast with :func:`~bunobee.models.ssp.forecast.forecast_ssp` under their own ``link`` (and ``exponent``).

        With ``in_sample=True`` the ``T`` training steps come first, as draws of the in-sample predictive
        distribution. For each posterior draw of ``sigma_h`` and ``sigma_q``, the filter's
        :meth:`~bunobee.models.ssp.filters.Filter.smooth` reruns on the training data. Then ``mu_samples`` is
        ``Z . natural(at_smooth)`` at each training step, and with ``noise_embed`` the observation noise
        ``N(0, sigma_h**2)`` of that draw is added to it. Without ``noise_embed``, ``forecast_samples`` is the
        smoothed mean, as on the forecast steps. Unlike ``idata_["mu"]``, which reads the filtered states, the
        smoothed states condition on every training step. The forecast steps are the same draws as with ``in_sample=False`` and the same
        seed, because the training steps' noise comes from a ``numpy`` generator of their own.

        Parameters
        ----------
        Z_future : np.ndarray
            Future design, ``(horizon, n_series, n_states)``, or ``(horizon, n_states)`` after a one-series fit.
            :func:`~bunobee.models.ssp.forecast.build_forecast_design` continues a training design. ``horizon`` may
            be 0 with ``in_sample=True``, for the in-sample draws alone.
        method : str
            How the future state path is propagated, by default ``"replay"``; the built-in filters also take
            ``"filter"``.
        noise_embed : bool
            Add the observation noise to ``forecast_samples``, on the training steps too with ``in_sample``, by
            default ``False``. The in-sample predictive distribution of the training ``y`` needs it.
        transform_callback : Callable | None
            Applied to ``forecast_samples`` only, e.g. to undo a normalisation, on the training steps too.
        in_sample : bool
            Put draws of the training steps, from the filter's smoothed states, in front of the forecast. By default
            ``False``: only the forecast steps, as the filter's ``forecast`` returns them.
        seed : int
            Seed of the forecast's ``numpy`` generator, by default 0. The training steps' noise uses
            ``numpy.random.default_rng([seed, 1])``.

        Returns
        -------
        xr.Dataset
            ``forecast_samples`` and ``mu_samples`` (plus ``eps_samples`` with ``noise_embed``), dims
            ``(sample, time, series)``. ``time`` counts steps from the training start, so after ``T`` training steps
            it is ``T .. T+horizon-1``, or ``0 .. T+horizon-1`` with ``in_sample=True``, and the boolean
            ``in_sample`` coord along it marks the training steps. A filter's own ``forecast`` gets the same labels
            on whatever it returns. A training step is NaN wherever the training ``Z`` is NaN, which :meth:`fit`
            allows only at a missing ``y``.

        Raises
        ------
        ValueError
            With ``in_sample=True``, if the filter's ``forecast`` does not return ``(sample, time, series)``
            variables, or returns a variable other than ``forecast_samples``, ``mu_samples`` and ``eps_samples``.
        """
        Z_future = np.asarray(Z_future, dtype=float)
        if self._single_series and Z_future.ndim == 2:
            Z_future = Z_future[:, None, :]
        forecast = self.filter.forecast(
            self.idata_,
            Z_future,
            method=method,
            noise_embed=noise_embed,
            transform_callback=transform_callback,
            seed=seed,
        )
        if not in_sample:
            return self._with_time(forecast)
        past = self._in_sample(forecast, noise_embed=noise_embed, transform_callback=transform_callback, seed=seed)
        joined = xr.concat([past, forecast.drop_vars(TIME_DIM, errors="ignore")], dim=TIME_DIM)
        return self._with_time(joined, in_sample=True)

    def _in_sample(
        self, forecast: xr.Dataset, *, noise_embed: bool, transform_callback: Callable | None, seed: int
    ) -> xr.Dataset:
        """Draws of the training steps, in the layout of ``forecast``, from the filter's smoothed states.

        Returns
        -------
        xr.Dataset
            The variables of ``forecast`` over ``(sample, time, series)`` with ``T`` training steps, and the
            ``sample`` / ``series`` coords of ``forecast``.
        """
        extra = sorted(set(forecast.data_vars) - set(_FORECAST_VARS))
        bad_dims = [name for name in forecast.data_vars if forecast[name].dims != _FORECAST_DIMS]
        if extra or bad_dims:
            raise ValueError(
                f"SSP: predict(in_sample=True) puts draws of the training steps in front of the forecast of "
                f"{type(self.filter).__name__}, so the forecast must hold only {list(_FORECAST_VARS)} over "
                f"{_FORECAST_DIMS}; got the variables {extra} and the dims of {bad_dims}"
            )
        inputs = self._train_inputs
        idata = self.idata_
        sigma_h = flatten_front_dim(np.asarray(idata["sigma_h"].values), n=2)
        sigma_q = flatten_front_dim(np.asarray(idata["sigma_q"].values), n=2)
        Z, positivity = inputs["Z"], inputs["positivity"]

        def smoothed_mu(draw: tuple[jnp.ndarray, jnp.ndarray]) -> jnp.ndarray:
            sh, sq = draw
            ss = StateSpace(
                a0=inputs["a0"],
                P0=inputs["P0"],
                Z=Z,
                sigma_h=sh,
                sigma_q=sq,
                positivity=positivity,
                a_obs=inputs["a_obs"],
                P_obs=inputs["P_obs"],
            )
            at_smooth, _ = self.filter.smooth(ss, inputs["y"], inputs["mask"])
            return jnp.einsum("tjs,ts->tj", Z, self.filter.natural(at_smooth, positivity))

        draws = (jnp.asarray(sigma_h), jnp.asarray(sigma_q))
        mu = np.asarray(jax.lax.map(smoothed_mu, draws, batch_size=_SMOOTH_BATCH), dtype=float)
        data_vars = {"mu_samples": mu}
        if noise_embed:
            # A generator of their own, so the forecast steps keep the draws of in_sample=False.
            rng = np.random.default_rng([seed, 1])
            eps = rng.standard_normal(mu.shape) * sigma_h[:, None, :]
            data_vars["eps_samples"] = eps
            samples = mu + eps
        else:
            samples = mu.copy()
        if transform_callback is not None:
            samples = transform_callback(samples)
        data_vars["forecast_samples"] = np.asarray(samples)
        past = xr.Dataset({name: (_FORECAST_DIMS, data_vars[name]) for name in forecast.data_vars})
        coords = {dim: forecast.coords[dim] for dim in ("sample", "series") if dim in forecast.coords}
        return past.assign_coords(coords)


def _check_filter(filter: object) -> Filter:
    """Return ``filter`` once it has every attribute and method of :class:`~bunobee.models.ssp.filters.Filter`.

    Raises
    ------
    TypeError
        If it lacks one, e.g. a filter name such as ``"ekf"``, which ``SSP`` no longer takes.
    """
    if isinstance(filter, str):
        raise TypeError(
            f"SSP: filter must be a Filter object, got the name {filter!r}; pass EKF(exponent=..., match=...) or "
            "Linear() from bunobee.models.ssp instead"
        )
    missing = [name for name in _FILTER_MEMBERS if not hasattr(filter, name)]
    if missing:
        raise TypeError(
            f"SSP: filter must have the attributes and methods of bunobee.models.ssp.Filter, but "
            f"{type(filter).__name__} lacks {missing}"
        )
    return filter  # type: ignore[return-value]


def _diagonal_P0(prior: xr.Dataset, what: str) -> np.ndarray:
    """Return the ``(state,)`` diagonal of ``prior``'s ``P0``, a ``(state,)`` or ``(state, state_dual)`` one.

    Raises
    ------
    ValueError
        If ``P0`` is a matrix with a non-zero entry off its diagonal.
    """
    P0 = np.asarray(prior["P0"].values, dtype=float)
    if P0.ndim == 1:
        return P0
    off = np.argwhere(~np.eye(P0.shape[0], dtype=bool) & (P0 != 0))
    if off.size:
        i, j = (int(k) for k in off[0])
        labels = prior["state"].values.tolist() if "state" in prior.coords else list(range(P0.shape[0]))
        raise ValueError(
            f"SSP: {what} has a full P0 with {len(off)} non-zero off-diagonal entries, e.g. "
            f"P0[{labels[i]!r}, {labels[j]!r}] = {float(P0[i, j])!r}. The SSP state space holds one variance per state "
            "(a diagonal P0), so it cannot carry correlated initial states; give a (state,) P0 or zero the "
            "off-diagonal entries."
        )
    return np.diag(P0).copy()


def _check_sigma_q_block(prior: xr.Dataset, family: str) -> str | None:
    """Check the ``sigma_q`` block is per state or compressed ``(2,)``.

    Returns ``None`` for a per-state block, else the prior's dim of the compressed block.
    """
    n_states = int(prior.sizes["state"])
    present = [name for name in _SIGMA_Q_VARS[family] if name in prior]
    shapes = {name: prior[name].shape for name in present}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"the sigma_q prior variables must share one shape, got {shapes}")
    shape = next(iter(shapes.values()))
    if shape not in ((n_states,), (2,)):
        raise ValueError(f"the sigma_q prior must have shape ({n_states},) or compressed (2,), got {shape}")
    if shape == (n_states,):
        return None
    return str(prior[present[0]].dims[0])


def _expand_sigma_q(sigma_q: jnp.ndarray, n_states: int) -> jnp.ndarray:
    """Expand a compressed ``(2,)`` ``sigma_q`` to ``(n_states,)``: the first state's, then the shared one."""
    if sigma_q.shape[-1] == n_states:
        return sigma_q
    return jnp.concatenate([sigma_q[..., :1], jnp.broadcast_to(sigma_q[..., 1:2], (*sigma_q.shape[:-1], n_states - 1))])


def _as_panel(y: np.ndarray, Z: np.ndarray, n_states: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(y, Z, single)`` as ``(n_steps, n_series)`` and ``(n_steps, n_series, n_states)`` arrays."""
    y = np.asarray(y, dtype=float)
    Z = np.asarray(Z, dtype=float)
    single = y.ndim == 1
    if single:
        y = y[:, None]
        if Z.ndim == 2:
            Z = Z[:, None, :]
    if y.ndim != 2:
        raise ValueError(f"y must be (n_steps,) or (n_steps, n_series), got shape {y.shape}")
    if Z.ndim != 3 or Z.shape[:2] != y.shape:
        raise ValueError(f"Z must be (n_steps, n_series, n_states) matching y {y.shape}, got shape {Z.shape}")
    if Z.shape[2] != n_states:
        raise ValueError(f"Z has {Z.shape[2]} states but the prior has {n_states}")
    return y, Z, single
