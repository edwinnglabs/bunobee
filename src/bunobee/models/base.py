"""The shared shell of the bunobee models: configure, ``fit``, then ``predict``.

Every model is configured at construction, fitted with :meth:`Forecaster.fit` and forecast with
:meth:`Forecaster.predict`. What the models share lives here: fitting the model's NumPyro model with its inference
method (see :mod:`bunobee.models.inference`), keeping the posterior as an ``xr.Dataset`` on ``idata_`` and what the
method leaves behind on ``mcmc_`` (NUTS) or ``guide_`` / ``params_`` / ``losses_`` (SVI, MAP), refusing to
forecast before a fit, and the time layout of every forecast.

Every forecast's ``time`` coordinate counts steps from the training start: ``0 .. T-1`` are the ``T`` training steps
and ``T .. T+h-1`` the ``h`` forecast steps, whichever model made it. A boolean ``in_sample`` coordinate along
``time`` marks the training steps, so an in-sample fit lines up with a forecast, and two models' forecasts with each
other, by their labels.

The numerical core stays functional. The filters in :mod:`bunobee.models.ssp` and the recursion in
:mod:`bunobee.models.dlt` are pure JAX functions, so ``jit``, ``vmap`` and ``grad`` work on them unchanged, and a
model class only calls them. :meth:`Forecaster.model` must be pure in its arguments: NumPyro traces it, so the data
comes in as arguments and the instance holds configuration only.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

import jax
import numpy as np
import xarray as xr
from numpyro.infer import MCMC, init_to_uniform

from bunobee.models.inference import DEFAULT_MCMC_ARGS, MAP, NUTS, SVI, Inference, Posterior

# The inference names are re-exported so they can be imported next to ``Forecaster``.
__all__ = [
    "DEFAULT_MCMC_ARGS",
    "Forecaster",
    "Inference",
    "MAP",
    "NUTS",
    "NotFittedError",
    "Posterior",
    "SVI",
    "SeedEnsemble",
]

SAMPLE_DIM = "sample"
TIME_DIM = "time"
#: The boolean coordinate along ``time`` that is ``True`` on the training steps of a forecast.
IN_SAMPLE_COORD = "in_sample"


class NotFittedError(RuntimeError):
    """Raised when a model is asked for its posterior or a forecast before :meth:`Forecaster.fit`."""


class Forecaster(ABC):
    """Base class of the bunobee models.

    A subclass supplies four things:

    - :meth:`model`, the NumPyro model, pure in its arguments.
    - :meth:`fit`, with the model's own data arguments. It turns them into the model's inputs and hands those to
      :meth:`_fit`, which runs the inference method and stores the posterior.
    - :meth:`_to_idata`, which turns the chain-grouped samples into the posterior ``xr.Dataset``.
    - :meth:`predict`, the forecast from the stored posterior. It passes its dataset through :meth:`_with_time`, so
      ``time`` counts steps from the training start and ``in_sample`` marks the training steps.

    It may also override :meth:`_init_strategy`, by default NumPyro's ``init_to_uniform``, and declare
    :attr:`inference_methods` and :attr:`series_plate`.

    Parameters
    ----------
    inference : Inference | None
        How :meth:`fit` fits the model, by default ``NUTS()``; see :mod:`bunobee.models.inference`. It must be an
        instance of one of :attr:`inference_methods`, and may subsample only a model with a :attr:`series_plate`.

    Raises
    ------
    ValueError
        If the model does not accept ``inference``.
    """

    #: The inference classes the model accepts; any other raises at construction.
    inference_methods: ClassVar[tuple[type, ...]] = (NUTS,)

    #: The name of the model's plate over series, or ``None`` when it has none it can subsample. A model with one
    #: opens it as ``with numpyro.plate(series_plate, n_series) as idx:`` and indexes its per-series data with
    #: ``idx``, so ``SVI(subsample=k)`` can draw ``k`` of the series at each step.
    series_plate: ClassVar[str | None] = None

    def __init__(self, inference: Inference | None = None) -> None:
        inference = NUTS() if inference is None else inference
        self._check_inference(inference)
        self.inference = inference
        self._idata: xr.Dataset | None = None
        self._posterior: Posterior | None = None
        self._n_train: int | None = None

    def _check_inference(self, inference: Inference) -> None:
        name = type(self).__name__
        if not isinstance(inference, self.inference_methods):
            accepted = ", ".join(cls.__name__ for cls in self.inference_methods)
            raise ValueError(f"{name} accepts inference by {accepted}, got {inference!r}")
        if isinstance(inference, SVI) and inference.subsample is not None and self.series_plate is None:
            raise ValueError(
                f"{name} has no series plate to subsample, so it fits by {inference.name} with subsample=None only"
            )

    @abstractmethod
    def model(self, **inputs: Any) -> None:
        """The NumPyro model. Its keyword arguments are the inputs :meth:`fit` builds."""

    @abstractmethod
    def fit(self, *args: Any, **kwargs: Any) -> Forecaster:
        """Fit the model to data and return ``self``."""

    @abstractmethod
    def predict(self, *args: Any, **kwargs: Any) -> xr.Dataset:
        """Forecast from the fitted posterior."""

    @abstractmethod
    def _to_idata(
        self, samples: Mapping[str, jax.Array], inputs: Mapping[str, Any], context: Mapping[str, Any]
    ) -> xr.Dataset:
        """Turn the chain-grouped samples of a :class:`~bunobee.models.inference.Posterior` into an ``xr.Dataset``.

        ``inputs`` are the model's inputs and ``context`` is whatever else :meth:`fit` passed to :meth:`_fit`.
        """

    def _init_strategy(self) -> Callable:
        """The init strategy of NUTS and of the SVI guides, by default ``init_to_uniform``."""
        return init_to_uniform

    def _inference_for(self, mcmc_args: Mapping[str, Any] | None) -> Inference:
        """The inference of one fit: :attr:`inference`, with ``mcmc_args`` on top when it is NUTS."""
        if mcmc_args is None:
            return self.inference
        if not isinstance(self.inference, NUTS):
            raise ValueError(
                f"mcmc_args only applies to NUTS, but this {type(self).__name__} fits by {self.inference.name}; "
                "configure it through inference= instead"
            )
        return self.inference.updated(mcmc_args)

    def _fit(
        self,
        inputs: Mapping[str, Any],
        *,
        n_train: int,
        mcmc_args: Mapping[str, Any] | None,
        seed: int,
        context: Mapping[str, Any] | None = None,
    ) -> Forecaster:
        """Fit :meth:`model` to ``inputs`` with the model's inference, then store the posterior.

        ``n_train`` is the number of training steps, kept as :attr:`n_train_` for :meth:`_with_time`. ``mcmc_args``,
        when given, is put on top of the model's ``NUTS`` settings for this fit only, and is an error under any other
        inference. ``context`` holds what :meth:`_to_idata` needs beyond the model's inputs, e.g. coordinate labels.
        The posterior is stored only once the fit and :meth:`_to_idata` both succeed, so a failed refit keeps the
        previous fit.
        """
        inference = self._inference_for(mcmc_args)
        posterior = inference.run(self, inputs, jax.random.PRNGKey(seed))
        idata = self._to_idata(posterior.samples, inputs, dict(context or {}))
        idata = idata.assign_attrs(inference=posterior.method)
        self._posterior, self._idata, self._n_train = posterior, idata, int(n_train)
        return self

    @property
    def n_train_(self) -> int:
        """The number of training steps of the last :meth:`fit`."""
        if self._n_train is None:
            raise NotFittedError(f"{type(self).__name__} is not fitted yet; call fit() first")
        return self._n_train

    def _with_time(self, forecast: xr.Dataset, *, in_sample: bool = False) -> xr.Dataset:
        """Label the ``time`` dim of a forecast by steps from the training start, and mark the training steps.

        Parameters
        ----------
        forecast : xr.Dataset
            A forecast with a ``time`` dim, its steps in order.
        in_sample : bool
            Whether the forecast's first step is the first training step. By default ``False``: it is the first step
            after the training end.

        Returns
        -------
        xr.Dataset
            ``forecast`` with ``time`` coords ``start .. start + n - 1`` for its ``n`` steps, where ``start`` is 0 with
            ``in_sample`` and :attr:`n_train_` without, and a boolean ``in_sample`` coord along ``time`` that is
            ``True`` before :attr:`n_train_`. After ``T`` training steps, an ``h``-step forecast has ``time``
            ``T .. T+h-1`` and ``in_sample`` all ``False``.
        """
        n_train = self.n_train_
        start = 0 if in_sample else n_train
        time = start + np.arange(forecast.sizes[TIME_DIM])
        return forecast.assign_coords({TIME_DIM: time, IN_SAMPLE_COORD: (TIME_DIM, time < n_train)})

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has stored a posterior."""
        return self._idata is not None

    @property
    def idata_(self) -> xr.Dataset:
        """The posterior from the last :meth:`fit`, with leading ``(chain, draw)`` dims.

        ``attrs["inference"]`` names the method that fitted it, e.g. ``"NUTS"``.
        """
        if self._idata is None:
            raise NotFittedError(f"{type(self).__name__} is not fitted yet; call fit() first")
        return self._idata

    def _extra(self, key: str) -> Any:
        if self._posterior is None:
            raise NotFittedError(f"{type(self).__name__} is not fitted yet; call fit() first")
        if key not in self._posterior.extras:
            raise AttributeError(f"{type(self).__name__} was fitted by {self._posterior.method}, which has no {key}_")
        return self._posterior.extras[key]

    @property
    def mcmc_(self) -> MCMC:
        """The ``numpyro.infer.MCMC`` of the last NUTS :meth:`fit`, for diagnostics such as ``print_summary()``."""
        return self._extra("mcmc")

    @property
    def guide_(self) -> Callable:
        """The autoguide of the last SVI or MAP :meth:`fit`."""
        return self._extra("guide")

    @property
    def params_(self) -> dict[str, jax.Array]:
        """The fitted guide parameters of the last SVI or MAP :meth:`fit`."""
        return self._extra("params")

    @property
    def losses_(self) -> jax.Array:
        """The ELBO loss at each step of the last SVI or MAP :meth:`fit`."""
        return self._extra("losses")


class SeedEnsemble:
    """Fit one :class:`Forecaster` with several seeds and pool their forecast draws.

    One fit depends on its seed: NUTS on its chains' start and SVI on its guide's start and optimiser noise, and a
    mean-field guide is also often too narrow. Pooling the draws of a few fits with different seeds steadies the
    forecast quantiles. The ensemble needs nothing from the model beyond the ``seed`` keyword of its ``fit`` and
    ``predict``, so it works for ``SSP``, ``DLT`` and ``HierarchicalCount`` alike.

    Parameters
    ----------
    model : Forecaster
        The configured model. It is not fitted itself: :meth:`fit` fits a deep copy of it per seed.
    seeds : int | Sequence[int]
        The fit seeds: an int ``k`` for ``range(k)``, or the seeds themselves, distinct. By default 3.

    Raises
    ------
    TypeError
        If ``model`` is not a :class:`Forecaster`.
    ValueError
        If ``seeds`` is not a positive int or a non-empty sequence of distinct ints.

    Examples
    --------
    >>> ensemble = SeedEnsemble(SSP(prior, inference=SVI()), seeds=3).fit(y, Z)  # doctest: +SKIP
    >>> ensemble.predict(Z_future)["forecast_samples"].dims  # doctest: +SKIP
    ('sample', 'time', 'series')
    """

    def __init__(self, model: Forecaster, seeds: int | Sequence[int] = 3) -> None:
        if not isinstance(model, Forecaster):
            raise TypeError(f"model must be a Forecaster, got {model!r}")
        self.model = model
        self.seeds = _check_seeds(seeds)
        self._members: list[Forecaster] | None = None

    def fit(self, *args: Any, **kwargs: Any) -> SeedEnsemble:
        """Fit a copy of the model per seed, passing the arguments on to its ``fit``, and return ``self``.

        The arguments are those of the model's own ``fit`` except ``seed``, which the ensemble sets. The members are
        stored only once every fit succeeds, so a failed refit keeps the previous fits.

        Raises
        ------
        TypeError
            If ``seed`` is passed.
        """
        if "seed" in kwargs:
            raise TypeError("the ensemble sets each fit's seed from seeds=; do not pass seed to fit()")
        members = [copy.deepcopy(self.model).fit(*args, seed=seed, **kwargs) for seed in self.seeds]
        self._members = members
        return self

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has stored the members."""
        return self._members is not None

    @property
    def members_(self) -> list[Forecaster]:
        """The fitted copies of the model, one per seed of :attr:`seeds`, in order."""
        if self._members is None:
            raise NotFittedError(f"{type(self).__name__} is not fitted yet; call fit() first")
        return self._members

    def predict(self, *args: Any, seed: int = 0, **kwargs: Any) -> xr.Dataset:
        """Forecast with every member and concatenate their draws along ``sample``.

        Parameters
        ----------
        *args, **kwargs
            Passed on to each member's ``predict``.
        seed : int
            Member ``i`` forecasts with seed ``seed + i``, so the members' forecast noise is not shared. By default 0.

        Returns
        -------
        xr.Dataset
            The members' forecasts, each variable with a ``sample`` dim concatenated along it in the order of
            :attr:`seeds`, so ``forecast_samples`` keeps its ``(sample, time, series)`` dims and holds the draws of
            every fit. ``sample`` is renumbered from 0, and its ``fit_seed`` coord names the fit seed of each draw.

        Raises
        ------
        ValueError
            If the members' forecasts do not share their other dims and coords.
        """
        forecasts = [member.predict(*args, seed=seed + i, **kwargs) for i, member in enumerate(self.members_)]
        sizes = [forecast.sizes[SAMPLE_DIM] for forecast in forecasts]
        pooled = xr.concat(
            [forecast.drop_vars(SAMPLE_DIM, errors="ignore") for forecast in forecasts],
            dim=SAMPLE_DIM,
            data_vars="minimal",
            coords="minimal",
            compat="equals",
            join="exact",
        )
        coords = {
            SAMPLE_DIM: np.arange(pooled.sizes[SAMPLE_DIM]),
            "fit_seed": (SAMPLE_DIM, np.repeat(np.asarray(self.seeds), sizes)),
        }
        return pooled.assign_coords(coords)


def _check_seeds(seeds: int | Sequence[int]) -> tuple[int, ...]:
    """The fit seeds of a :class:`SeedEnsemble`: ``range(seeds)`` for an int, else the distinct ints given."""
    if isinstance(seeds, (int, np.integer)) and not isinstance(seeds, bool):
        if seeds < 1:
            raise ValueError(f"seeds must be a positive int or a sequence of distinct ints, got {seeds!r}")
        return tuple(range(int(seeds)))
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, Sequence):
        raise ValueError(f"seeds must be a positive int or a sequence of distinct ints, got {seeds!r}")
    out = tuple(seeds)
    valid = all(isinstance(seed, (int, np.integer)) and not isinstance(seed, bool) for seed in out)
    if not out or not valid or len(set(out)) != len(out):
        raise ValueError(f"seeds must be a positive int or a sequence of distinct ints, got {seeds!r}")
    return tuple(int(seed) for seed in out)
