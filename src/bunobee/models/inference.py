"""Swappable inference for the bunobee models: :class:`NUTS`, :class:`SVI` or :class:`MAP`.

A model is fitted by the inference method it was constructed with (``SSP(prior, inference=SVI())``). Each method
implements the :class:`Inference` protocol: ``run(model, inputs, key)`` fits ``model.model`` to ``inputs`` and returns
a :class:`Posterior`, whose samples are grouped by chain for every method, so the posterior always has leading
``(chain, draw)`` dims. SVI and MAP draws come back as one chain.

- :class:`NUTS` is the sampler :meth:`~bunobee.models.base.Forecaster.fit` has always run, with the model's
  ``_init_strategy()``.
- :class:`SVI` fits an ``AutoNormal`` (or ``AutoDelta``) guide with a one-cycle Adam schedule and global-norm gradient
  clipping, then draws the posterior from the guide. With ``subsample=k`` each step sees ``k`` series, drawn from the
  model's series plate (:attr:`~bunobee.models.base.Forecaster.series_plate`), which is how a pooled model over
  tens of thousands of series fits when NUTS cannot. ``stratify_by=<level>`` draws each step's series from every
  group of a hierarchy level, and ``average_last=n`` keeps the guide parameters averaged over the last ``n`` steps.
- :class:`MAP` is SVI with an ``AutoDelta`` guide and one draw.

SVI and MAP need ``optax``, from the optional ``optim`` extra: ``pip install 'bunobee[optim]'``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from numpyro import handlers
from numpyro.infer import MCMC, Predictive, Trace_ELBO
from numpyro.infer import NUTS as _NUTSKernel
from numpyro.infer import SVI as _SVI
from numpyro.infer.autoguide import AutoDelta, AutoNormal
from numpyro.primitives import Messenger

from bunobee.hierarchy import Level

if TYPE_CHECKING:
    from bunobee.models.base import Forecaster

#: Sampler settings :class:`NUTS` uses for any key it is not given.
DEFAULT_MCMC_ARGS: dict[str, Any] = {"num_warmup": 500, "num_samples": 500, "num_chains": 1, "progress_bar": False}

#: The guides :class:`SVI` accepts, by name.
GUIDES: dict[str, type] = {"normal": AutoNormal, "delta": AutoDelta}


@dataclass(frozen=True)
class Posterior:
    """What an :class:`Inference` run returns.

    Attributes
    ----------
    samples : dict[str, jax.Array]
        Every latent and deterministic site of the model, each with leading ``(chain, draw)`` dims, as
        ``mcmc.get_samples(group_by_chain=True)`` returns them.
    method : str
        The name of the inference method, e.g. ``"NUTS"``; the fitted model stores it as ``idata_.attrs["inference"]``.
    extras : dict[str, Any]
        What is specific to the method: ``mcmc`` for NUTS; ``guide``, ``params`` and ``losses`` for SVI and MAP.
    """

    samples: dict[str, jax.Array]
    method: str
    extras: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Inference(Protocol):
    """An inference method: fits a model's NumPyro model and returns its :class:`Posterior`."""

    #: Short name of the method, stored as ``idata_.attrs["inference"]``.
    name: str

    def run(self, model: Forecaster, inputs: Mapping[str, Any], key: jax.Array) -> Posterior:
        """Fit ``model.model`` to ``inputs`` with the random ``key`` and return the posterior."""
        ...


class NUTS:
    """NUTS through ``numpyro.infer.MCMC``, started from the model's ``_init_strategy()``.

    Parameters
    ----------
    num_warmup, num_samples, num_chains : int
        Passed to ``numpyro.infer.MCMC``, by default 500, 500 and 1.
    progress_bar : bool
        Show the sampler's progress bar, by default ``False``.
    kernel_args : Mapping | None
        Keyword arguments for the ``numpyro.infer.NUTS`` kernel, e.g. ``target_accept_prob``.
    **mcmc_args
        Any other keyword argument of ``numpyro.infer.MCMC``, e.g. ``thinning`` or ``chain_method``.

    Examples
    --------
    >>> NUTS(num_warmup=200, num_samples=200).mcmc_args["num_samples"]
    200
    """

    name = "NUTS"

    def __init__(
        self,
        num_warmup: int = DEFAULT_MCMC_ARGS["num_warmup"],
        num_samples: int = DEFAULT_MCMC_ARGS["num_samples"],
        num_chains: int = DEFAULT_MCMC_ARGS["num_chains"],
        *,
        progress_bar: bool = DEFAULT_MCMC_ARGS["progress_bar"],
        kernel_args: Mapping[str, Any] | None = None,
        **mcmc_args: Any,
    ) -> None:
        #: The keyword arguments of ``numpyro.infer.MCMC``.
        self.mcmc_args: dict[str, Any] = {
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "num_chains": num_chains,
            "progress_bar": progress_bar,
            **mcmc_args,
        }
        #: The keyword arguments of the ``numpyro.infer.NUTS`` kernel.
        self.kernel_args: dict[str, Any] = dict(kernel_args or {})

    def updated(self, mcmc_args: Mapping[str, Any]) -> NUTS:
        """Return a copy with ``mcmc_args`` on top of this one's ``mcmc_args``."""
        return NUTS(kernel_args=self.kernel_args, **{**self.mcmc_args, **dict(mcmc_args)})

    def run(self, model: Forecaster, inputs: Mapping[str, Any], key: jax.Array) -> Posterior:
        """Sample ``model.model`` by NUTS; the posterior keeps the ``numpyro.infer.MCMC`` as ``extras["mcmc"]``."""
        kernel = _NUTSKernel(model.model, init_strategy=model._init_strategy(), **self.kernel_args)
        mcmc = MCMC(kernel, **self.mcmc_args)
        mcmc.run(key, **inputs)
        return Posterior(mcmc.get_samples(group_by_chain=True), self.name, {"mcmc": mcmc})

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.mcmc_args.items())
        return f"NUTS({args}, kernel_args={self.kernel_args!r})"


class SVI:
    """Stochastic variational inference with an autoguide, then posterior draws from the guide.

    The ELBO is minimised by Adam on a one-cycle cosine schedule that peaks at ``peak_lr`` (or on ``schedule``), with
    gradients clipped to a global norm of ``clip_norm``. The guide starts from the model's ``_init_strategy()``.

    Parameters
    ----------
    guide : {"normal", "delta"}
        ``"normal"`` for ``AutoNormal`` (the default), ``"delta"`` for ``AutoDelta``, a point estimate.
    subsample : int | None
        Series per step. When set, each step subsamples the model's series plate
        (:attr:`~bunobee.models.base.Forecaster.series_plate`) to ``subsample`` series, and the likelihood inside it
        is scaled up to all of them. The posterior is still drawn for every series. By default ``None``, every series
        at every step.
    steps : int
        Optimisation steps, by default 2000.
    peak_lr : float
        Peak learning rate of the one-cycle schedule, by default 0.03.
    clip_norm : float
        Global norm the gradients are clipped to, by default 10.
    num_draws : int
        Posterior draws taken from the fitted guide, by default 500. They come back as one chain.
    progress_bar : bool
        Show the optimiser's progress bar, by default ``False``.
    schedule : Callable | None
        The learning rate of each step, an ``optax`` schedule such as ``optax.linear_onecycle_schedule(steps, 0.03)``.
        By default ``None``, ``optax.cosine_onecycle_schedule(steps, peak_lr)``; ``peak_lr`` is not used otherwise.
    stratify_by : str | Level | None
        A level of the model's hierarchy, by name or as a :class:`~bunobee.hierarchy.Level`, to stratify the
        subsample by; needs ``subsample``. Each step then draws its ``subsample`` series from every group of the level,
        at least one per group and otherwise in proportion to the group's size, so every group is in every step. The
        subsample must be at least the number of groups. The likelihood is still scaled up by
        ``n_series / subsample``, so a group whose share is rounded up weighs slightly more. By default ``None``, the
        series are drawn uniformly at random.
    average_last : int | None
        Keep the mean of the guide parameters over the last ``average_last`` steps instead of those of the last step,
        so the noise of the final steps does not pass into the posterior. At most ``steps``. By default ``None``, the
        parameters of the last step.

    Examples
    --------
    >>> SVI(subsample=1500, steps=5000)  # doctest: +ELLIPSIS
    SVI(guide='normal', subsample=1500, steps=5000, ...)
    >>> SVI(subsample=1500, stratify_by="store", average_last=200).average_last
    200
    """

    name = "SVI"

    def __init__(
        self,
        guide: str = "normal",
        subsample: int | None = None,
        steps: int = 2000,
        peak_lr: float = 0.03,
        clip_norm: float = 10.0,
        num_draws: int = 500,
        *,
        progress_bar: bool = False,
        schedule: Callable[[Any], Any] | None = None,
        stratify_by: str | Level | None = None,
        average_last: int | None = None,
    ) -> None:
        if guide not in GUIDES:
            raise ValueError(f"guide must be one of {sorted(GUIDES)}, got {guide!r}")
        if subsample is not None and not (isinstance(subsample, int) and subsample >= 1):
            raise ValueError(f"subsample must be a positive int or None, got {subsample!r}")
        if not (isinstance(steps, int) and steps >= 1):
            raise ValueError(f"steps must be a positive int, got {steps!r}")
        if not (isinstance(num_draws, int) and num_draws >= 1):
            raise ValueError(f"num_draws must be a positive int, got {num_draws!r}")
        if not peak_lr > 0:
            raise ValueError(f"peak_lr must be positive, got {peak_lr}")
        if not clip_norm > 0:
            raise ValueError(f"clip_norm must be positive, got {clip_norm}")
        if schedule is not None and not callable(schedule):
            raise ValueError(f"schedule must be an optax schedule (a callable of the step) or None, got {schedule!r}")
        if stratify_by is not None:
            if not isinstance(stratify_by, (str, Level)):
                raise ValueError(f"stratify_by must be a hierarchy level name, a Level or None, got {stratify_by!r}")
            if subsample is None:
                raise ValueError("stratify_by needs subsample: it stratifies the series each step subsamples")
        if average_last is not None and not (isinstance(average_last, int) and 1 <= average_last <= steps):
            raise ValueError(f"average_last must be an int in [1, steps={steps}] or None, got {average_last!r}")
        self.guide = guide
        self.subsample = subsample
        self.steps = steps
        self.peak_lr = float(peak_lr)
        self.clip_norm = float(clip_norm)
        self.num_draws = num_draws
        self.progress_bar = progress_bar
        self.schedule = schedule
        self.stratify_by = stratify_by
        self.average_last = average_last

    def run(self, model: Forecaster, inputs: Mapping[str, Any], key: jax.Array) -> Posterior:
        """Fit the guide to ``model.model``, then draw the posterior from it.

        The posterior keeps the guide, its fitted parameters and the loss per step as ``extras["guide"]``,
        ``extras["params"]`` and ``extras["losses"]``. With ``average_last``, ``extras["params"]`` is the mean over
        the last steps, and the posterior is drawn at it.
        """
        optim = self._optimizer()
        fit_key, draw_key = jax.random.split(key)
        init_loc_fn = model._init_strategy()
        guide_cls = GUIDES[self.guide]

        train_model = model.model
        strata = None
        if self.subsample is not None:
            if model.series_plate is None:
                raise ValueError(f"{type(model).__name__} has no series plate, so SVI cannot subsample it")
            if self.stratify_by is not None:
                strata = self._strata(model)
            train_model = _subsample_plate(model.model, model.series_plate, self.subsample, strata)
        guide = guide_cls(train_model, init_loc_fn=init_loc_fn)
        # The model replays the guide's subsample indices, so a stratified subsample is drawn in the guide too.
        train_guide = guide if strata is None else _subsample_plate(guide, model.series_plate, self.subsample, strata)
        svi = _SVI(train_model, train_guide, optim, Trace_ELBO())
        if self.average_last is None:
            result = svi.run(fit_key, self.steps, progress_bar=self.progress_bar, **inputs)
            params, losses = result.params, result.losses
        else:
            params, losses = self._run_averaged(svi, fit_key, inputs)

        # A guide fitted on subsamples draws only a subsample; a fresh guide over the full plate reads the same
        # full-size parameters and draws every series.
        draw_guide = guide if self.subsample is None else guide_cls(model.model, init_loc_fn=init_loc_fn)
        draws = Predictive(
            model.model,
            guide=draw_guide,
            params=params,
            num_samples=self.num_draws,
            return_sites=_posterior_sites(model.model, inputs),
        )(draw_key, **inputs)
        samples = {name: value[None] for name, value in draws.items()}
        return Posterior(samples, self.name, {"guide": guide, "params": params, "losses": losses})

    def _strata(self, model: Forecaster) -> np.ndarray:
        """The group of every series in the level ``stratify_by`` names, from the model's ``hierarchy``."""
        spec = self.stratify_by
        if isinstance(spec, Level):
            return spec.group_idx
        hierarchy = getattr(model, "hierarchy", None)
        if hierarchy is None:
            raise ValueError(
                f"stratify_by={spec!r} names a hierarchy level, but {type(model).__name__} has no hierarchy; "
                "give the model a hierarchy= or pass a Level"
            )
        return hierarchy[spec].group_idx

    def _run_averaged(self, svi: _SVI, key: jax.Array, inputs: Mapping[str, Any]) -> tuple[Any, jax.Array]:
        """Run ``svi`` for ``steps`` steps; return the mean parameters over the last ``average_last`` and the losses.

        The steps are those ``svi.run`` takes, so the run follows the same path as without averaging.
        """
        n_avg = self.average_last
        n_head = self.steps - n_avg
        if n_head:
            head = svi.run(key, n_head, progress_bar=self.progress_bar, **inputs)
            state, head_losses = head.state, [head.losses]
        else:
            state, head_losses = svi.init(key, **inputs), []

        def step(carry: tuple[Any, Any], _: None) -> tuple[tuple[Any, Any], jax.Array]:
            state, total = carry
            state, loss = svi.update(state, **inputs)
            return (state, jax.tree.map(jnp.add, total, svi.get_params(state))), loss

        zeros = jax.tree.map(jnp.zeros_like, svi.get_params(state))
        (_, total), tail_losses = jax.lax.scan(step, (state, zeros), None, length=n_avg)
        params = jax.tree.map(lambda value: value / n_avg, total)
        return params, jnp.concatenate([*head_losses, tail_losses])

    def _optimizer(self) -> Any:
        try:
            import optax
            from numpyro.optim import optax_to_numpyro
        except ModuleNotFoundError as exc:  # pragma: no cover - only hit without the optim extra
            raise ModuleNotFoundError(
                f"{type(self).__name__} requires the optional 'optim' extra (missing: {exc.name}). "
                "Install it with: pip install 'bunobee[optim]'"
            ) from exc
        schedule = self.schedule
        if schedule is None:
            schedule = optax.cosine_onecycle_schedule(transition_steps=self.steps, peak_value=self.peak_lr)
        return optax_to_numpyro(optax.chain(optax.clip_by_global_norm(self.clip_norm), optax.adam(schedule)))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(guide={self.guide!r}, subsample={self.subsample!r}, steps={self.steps}, "
            f"peak_lr={self.peak_lr}, clip_norm={self.clip_norm}, num_draws={self.num_draws}{self._extra_repr()})"
        )

    def _extra_repr(self) -> str:
        """The ``stratify_by`` and ``average_last`` settings for the repr, those that are set."""
        stratify_by = self.stratify_by.name if isinstance(self.stratify_by, Level) else self.stratify_by
        settings = {"stratify_by": stratify_by, "average_last": self.average_last}
        return "".join(f", {name}={value!r}" for name, value in settings.items() if value is not None)


class MAP(SVI):
    """Maximum a posteriori: :class:`SVI` with an ``AutoDelta`` guide and one draw.

    The posterior has ``chain=1`` and ``draw=1``: the point estimate of every latent site, with the deterministic
    sites computed at it.

    Parameters
    ----------
    steps, peak_lr, clip_norm, subsample, progress_bar, schedule, stratify_by, average_last
        As for :class:`SVI`.

    Examples
    --------
    >>> MAP(steps=500).num_draws
    1
    """

    name = "MAP"

    def __init__(
        self,
        steps: int = 2000,
        peak_lr: float = 0.03,
        clip_norm: float = 10.0,
        subsample: int | None = None,
        *,
        progress_bar: bool = False,
        schedule: Callable[[Any], Any] | None = None,
        stratify_by: str | Level | None = None,
        average_last: int | None = None,
    ) -> None:
        super().__init__(
            guide="delta",
            subsample=subsample,
            steps=steps,
            peak_lr=peak_lr,
            clip_norm=clip_norm,
            num_draws=1,
            progress_bar=progress_bar,
            schedule=schedule,
            stratify_by=stratify_by,
            average_last=average_last,
        )

    def __repr__(self) -> str:
        return (
            f"MAP(steps={self.steps}, peak_lr={self.peak_lr}, clip_norm={self.clip_norm}, "
            f"subsample={self.subsample!r}{self._extra_repr()})"
        )


class _subsample_plate(Messenger):
    """Run ``fn`` with the plate ``name`` subsampled to ``size``, as ``numpyro.plate(name, n, subsample_size=size)``.

    With ``strata``, the group of every series of the plate, the subsample is drawn by :func:`_stratified_subsample`
    instead of uniformly at random.
    """

    def __init__(self, fn: Callable, name: str, size: int, strata: np.ndarray | None = None) -> None:
        self.name = name
        self.size = size
        self.strata = None if strata is None else np.asarray(strata)
        super().__init__(fn)

    def process_message(self, msg: dict) -> None:
        if msg["type"] != "plate" or msg["name"] != self.name:
            return
        full_size = msg["args"][0]
        if self.size > full_size:
            raise ValueError(f"subsample={self.size} is more than the {full_size} series of plate {self.name!r}")
        msg["args"] = (full_size, self.size)
        if self.size != full_size:
            # None makes the outer seed handler draw the subsample indices.
            msg["value"] = None
            if self.strata is not None:
                if self.strata.shape != (full_size,):
                    raise ValueError(
                        f"stratify_by groups {self.strata.size} series but plate {self.name!r} has {full_size}"
                    )
                msg["fn"] = _stratified_subsample(self.strata, self.size)


def _stratum_sizes(strata: np.ndarray, size: int) -> np.ndarray:
    """How many of a stratified subsample of ``size`` series each group gets.

    Every group with series gets at least one, and no more than it has; the rest follow the groups' sizes, by the
    largest remainder.

    Parameters
    ----------
    strata : np.ndarray
        Integer group of every series, shape ``(n_series,)``.
    size : int
        Series in the subsample, at least the number of groups with series and at most ``n_series``.

    Returns
    -------
    np.ndarray
        Series of each group in the subsample, shape ``(strata.max() + 1,)``, summing to ``size``.

    Examples
    --------
    >>> _stratum_sizes(np.array([0, 0, 0, 0, 0, 0, 1, 1, 2]), 4).tolist()
    [2, 1, 1]
    """
    counts = np.bincount(strata)
    n_groups = int((counts > 0).sum())
    if not n_groups <= size <= counts.sum():
        raise ValueError(
            f"a stratified subsample needs between the {n_groups} groups and the {counts.sum()} series, got {size}"
        )
    target = size * counts / counts.sum()
    alloc = np.where(counts > 0, np.clip(np.floor(target), 1, counts), 0).astype(np.int64)
    while alloc.sum() < size:
        room = np.where(alloc < counts, target - alloc, -np.inf)
        alloc[np.argmax(room)] += 1
    while alloc.sum() > size:
        spare = np.where(alloc > 1, target - alloc, np.inf)
        alloc[np.argmin(spare)] -= 1
    return alloc


def _stratified_subsample(strata: np.ndarray, size: int) -> Callable[..., jax.Array]:
    """A plate's subsample function that draws :func:`_stratum_sizes` series from each group, without replacement.

    Parameters
    ----------
    strata : np.ndarray
        Integer group of every series of the plate, shape ``(n_series,)``.
    size : int
        Series in the subsample.

    Returns
    -------
    Callable
        ``fn(n_series, size, rng_key)``, the signature of the plate's own subsample function, returning ``size``
        distinct series indices, grouped by group.
    """
    strata = np.asarray(strata)
    counts = np.bincount(strata)
    alloc = _stratum_sizes(strata, size)
    starts = np.cumsum(counts) - counts
    # Sorted by group then by a uniform key, the series of each group form a block in random order; take the first
    # alloc[g] of block g.
    positions = jnp.asarray(np.concatenate([start + np.arange(n) for start, n in zip(starts, alloc)]))
    groups = jnp.asarray(strata)

    def fn(full_size: int, subsample_size: int, rng_key: jax.Array | None = None) -> jax.Array:
        if rng_key is None:
            raise ValueError("a stratified subsample needs a random key; only SVI subsamples")
        keys = jax.random.uniform(rng_key, (full_size,))
        return jnp.lexsort((keys, groups))[positions]

    return fn


def _posterior_sites(model: Callable, inputs: Mapping[str, Any]) -> list[str]:
    """The sites ``mcmc.get_samples()`` would return for ``model``: its latent sample sites and deterministic ones."""
    trace = handlers.trace(handlers.seed(model, jax.random.PRNGKey(0))).get_trace(**inputs)
    return [
        name
        for name, site in trace.items()
        if (site["type"] == "sample" and not site["is_observed"]) or site["type"] == "deterministic"
    ]
