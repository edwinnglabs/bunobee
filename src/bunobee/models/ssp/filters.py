"""The filters an SSP fit runs on, each owning everything that depends on it.

A :class:`Filter` bundles what used to be spread over :class:`~bunobee.models.ssp.model.SSP`: the forecast ``link``,
the move of the natural-scale prior to the filter's scale (:meth:`Filter.prepare`), the filter and smoother runs on a
:class:`~bunobee.models.ssp.state_space.StateSpace`, the map from filter-scale states to natural values
(:meth:`Filter.natural`), and the forecast of a fitted posterior (:meth:`Filter.forecast`). So a posterior is always
forecast under the dynamics and positivity mechanism it was fitted with.

Two filters are built in:

- :class:`EKF`: :func:`~bunobee.models.ssp.kalman_1d_st_ekf.kalman_filter_1d_ekf_st`. A positivity state is a
  log-intensity ``a`` whose natural value is ``exp(exponent * a)``; the link is ``"exp"``.
- :class:`Linear`: :func:`~bunobee.models.ssp.kalman_1d_st.kalman_filter_1d_st`. A positivity state is on the
  natural scale and floored by the filter; the link is ``"identity"``.

Each implements its own :meth:`~Filter.forecast`, even where the two repeat code, so a filter is never forecast
under other dynamics than the ones it fits. A filter of your own needs only the attributes and methods of
:class:`Filter`; it does not subclass anything.

The state space is a random walk with diagonal ``P0`` and process noise, as :class:`StateSpace` holds them; the
built-in filters expand ``P0`` to the full matrix their kernels take.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from bunobee.models.ssp.forecast import EXP_CLIP, forecast_ssp
from bunobee.models.ssp.kalman_1d_st import kalman_filter_1d_st, kalman_rts_smoother_1d_st
from bunobee.models.ssp.kalman_1d_st_ekf import kalman_filter_1d_ekf_st, kalman_rts_smoother_1d_ekf_st
from bunobee.models.ssp.prior import SspPrior
from bunobee.models.ssp.state_space import StateSpace
from bunobee.models.ssp.transforms import MatchMode, _unwrap, _validate_match, _with_full_P0, transform_to_ekf_st


@runtime_checkable
class Filter(Protocol):
    """What an SSP fit needs from its filter.

    A filter is any object with these attributes and methods; it does not subclass :class:`Filter`. ``isinstance``
    checks only that they exist.

    Attributes
    ----------
    link : str
        How the posterior's positivity states read on the natural scale: ``"exp"`` for log-intensities,
        ``"identity"`` for natural-scale states. Recorded in ``idata.attrs["link"]``.
    """

    link: str

    def check(self, ss: StateSpace) -> None:
        """Raise if ``ss`` is not a state space this filter can run on.

        Parameters
        ----------
        ss : StateSpace
            The filter-scale state space of one fit.

        Raises
        ------
        TypeError
            If ``ss`` is not a :class:`~bunobee.models.ssp.state_space.StateSpace`.
        ValueError
            If its values break the filter's requirements.
        """
        ...

    def prepare(self, prior: SspPrior | xr.Dataset) -> SspPrior | xr.Dataset:
        """Move the natural-scale prior to the filter's scale.

        Parameters
        ----------
        prior : SspPrior | xr.Dataset
            The natural-scale SSP prior a user writes.

        Returns
        -------
        SspPrior | xr.Dataset
            The prior on the scale the filter runs on.
        """
        ...

    def filter(
        self, ss: StateSpace, y: jnp.ndarray, mask: jnp.ndarray | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run the filter over ``y``.

        Parameters
        ----------
        ss : StateSpace
            The filter-scale state space, ``T`` steps of ``N`` series on ``S`` states.
        y : jnp.ndarray, shape (T, N)
            Observations; may hold NaN where ``mask`` is ``False``.
        mask : jnp.ndarray | None, shape (T, N)
            ``True`` where ``y`` is observed, or ``None`` when every entry is.

        Returns
        -------
        tuple
            ``(lp, at, Pt)``: the scalar log likelihood, the states ``(T, S)`` and their covariances ``(T, S, S)``,
            on the filter's scale.
        """
        ...

    def smooth(
        self, ss: StateSpace, y: jnp.ndarray, mask: jnp.ndarray | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Run the smoother over ``y``; the arguments are those of :meth:`filter`.

        Returns
        -------
        tuple
            ``(at_smooth, Pt_smooth)``: the smoothed states ``(T, S)`` and covariances ``(T, S, S)``, on the
            filter's scale.
        """
        ...

    def natural(self, a: jnp.ndarray, positivity: jnp.ndarray) -> jnp.ndarray:
        """Map filter-scale states to their natural values.

        Parameters
        ----------
        a : jnp.ndarray, shape (..., S)
            States on the filter's scale.
        positivity : jnp.ndarray, shape (S,)
            Boolean, ``True`` for the positivity states.

        Returns
        -------
        jnp.ndarray
            ``a`` on the natural scale, same shape.
        """
        ...

    def forecast(
        self,
        idata: xr.Dataset,
        Z_future: np.ndarray,
        *,
        method: str = "replay",
        noise_embed: bool = False,
        transform_callback: Callable | None = None,
        seed: int = 0,
    ) -> xr.Dataset:
        """Forecast a posterior this filter fitted.

        Parameters
        ----------
        idata : xr.Dataset
            The fitted posterior: ``at``, ``sigma_q`` and ``sigma_h`` over ``(chain, draw, ...)``, and optionally
            the ``positivity`` mask and the ``link`` / ``exponent`` attrs.
        Z_future : np.ndarray, shape (horizon, N, S)
            Future design.
        method : str
            How the future state path is propagated; the filter decides which values it supports.
        noise_embed : bool
            Whether ``forecast_samples`` includes the observation noise.
        transform_callback : Callable | None
            Applied to ``forecast_samples`` only.
        seed : int
            Seed of the forecast's random draws.

        Returns
        -------
        xr.Dataset
            ``forecast_samples`` and ``mu_samples`` (plus ``eps_samples`` with ``noise_embed``) over
            ``(sample, time, series)``.
        """
        ...


@dataclass(frozen=True)
class EKF:
    """The multi-series extended Kalman filter, with log-intensity positivity states.

    A positivity state is a log-intensity ``a`` whose natural value is ``exp(exponent * a)``, with
    ``exponent * a`` clipped to ``[-EXP_CLIP, EXP_CLIP]`` as in the filter; the other states are linear. Wraps
    :func:`~bunobee.models.ssp.kalman_1d_st_ekf.kalman_filter_1d_ekf_st` and
    :func:`~bunobee.models.ssp.kalman_1d_st_ekf.kalman_rts_smoother_1d_ekf_st`.

    Parameters
    ----------
    exponent : float
        ``k`` in ``exp(k * a)``, by default 0.5. Must be positive.
    match : {"mean", "median", "linearize"}
        Moment-matching mode of :meth:`prepare`'s a-space transform, by default ``"mean"``.

    Raises
    ------
    ValueError
        If ``exponent`` is not a positive finite number or ``match`` is not a known mode.

    Examples
    --------
    >>> ekf = EKF(exponent=1.0)
    >>> ekf.link
    'exp'
    """

    #: Positivity states are log-intensities.
    link: ClassVar[str] = "exp"

    exponent: float = 0.5
    match: MatchMode = "mean"

    def __post_init__(self) -> None:
        exponent = float(self.exponent)
        if not (np.isfinite(exponent) and exponent > 0):
            raise ValueError(f"EKF: exponent must be a positive finite number, got {self.exponent!r}")
        object.__setattr__(self, "exponent", exponent)
        _validate_match(self.match)

    def check(self, ss: StateSpace) -> None:
        """Raise if ``ss`` is not a :class:`StateSpace` with a finite ``a0`` and a finite, non-negative ``P0``."""
        _check_common(ss, "EKF")

    def prepare(self, prior: SspPrior | xr.Dataset) -> xr.Dataset:
        """Move the natural-scale prior to a-space with :func:`~bunobee.models.ssp.transforms.transform_to_ekf_st`.

        A diagonal ``(state,)`` ``P0`` is expanded to ``(state, state_dual)`` first, so the result always has a full
        ``P0``. A positivity state's ``a0`` must be positive.

        Parameters
        ----------
        prior : SspPrior | xr.Dataset
            The natural-scale prior, with its ``sigma_q`` block.

        Returns
        -------
        xr.Dataset
            The a-space prior, ``transform_to_ekf_st(prior, exponent, match)``.
        """
        return transform_to_ekf_st(_with_full_P0(_unwrap(prior)), self.exponent, self.match)

    def filter(
        self, ss: StateSpace, y: jnp.ndarray, mask: jnp.ndarray | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run :func:`~bunobee.models.ssp.kalman_1d_st_ekf.kalman_filter_1d_ekf_st`; see :meth:`Filter.filter`.

        Returns
        -------
        tuple
            ``(lp, at, Pt)``: the log likelihood, and the filtered a-space states and covariances.
        """
        lp, at, Pt, *_ = kalman_filter_1d_ekf_st(logp=True, exponent=self.exponent, mask=mask, y=y, **_kernel_args(ss))
        return lp, at, Pt

    def smooth(
        self, ss: StateSpace, y: jnp.ndarray, mask: jnp.ndarray | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Run :func:`~bunobee.models.ssp.kalman_1d_st_ekf.kalman_rts_smoother_1d_ekf_st`; see :meth:`Filter.smooth`."""
        return kalman_rts_smoother_1d_ekf_st(exponent=self.exponent, mask=mask, y=y, **_kernel_args(ss))

    def natural(self, a: jnp.ndarray, positivity: jnp.ndarray) -> jnp.ndarray:
        """``exp(exponent * a)`` on the positivity states, clipped as in the filter, and ``a`` on the others."""
        a = jnp.asarray(a)
        lam = jnp.exp(jnp.clip(self.exponent * a, -EXP_CLIP, EXP_CLIP))
        return jnp.where(jnp.asarray(positivity, dtype=bool), lam, a)

    def forecast(
        self,
        idata: xr.Dataset,
        Z_future: np.ndarray,
        *,
        method: str = "replay",
        noise_embed: bool = False,
        transform_callback: Callable | None = None,
        seed: int = 0,
    ) -> xr.Dataset:
        """Forecast with :func:`~bunobee.models.ssp.forecast.forecast_ssp`, ``link="exp"`` and this ``exponent``.

        See :meth:`Filter.forecast` for the arguments; ``method`` is ``"replay"`` or ``"filter"``.

        Raises
        ------
        ValueError
            If ``idata.attrs`` records another ``link`` or ``exponent``: the posterior was not fitted by this filter.
        """
        _check_attrs(idata, "EKF", link=self.link, exponent=self.exponent)
        return forecast_ssp(
            idata,
            Z_future,
            method=method,
            link=self.link,
            exponent=self.exponent,
            noise_embed=noise_embed,
            transform_callback=transform_callback,
            seed=seed,
        )


@dataclass(frozen=True)
class Linear:
    """The multi-series linear Kalman filter, with floored natural-scale positivity states.

    A positivity state is on the natural scale; the filter pulls a violating state back and floors it at
    :data:`~bunobee.models.ssp.forecast.POSITIVITY_FLOOR` every step. Wraps
    :func:`~bunobee.models.ssp.kalman_1d_st.kalman_filter_1d_st` and
    :func:`~bunobee.models.ssp.kalman_1d_st.kalman_rts_smoother_1d_st`, with random-walk states.

    Examples
    --------
    >>> Linear().link
    'identity'
    """

    #: Positivity states are on the natural scale.
    link: ClassVar[str] = "identity"

    def check(self, ss: StateSpace) -> None:
        """Raise if ``ss`` is not a :class:`StateSpace` with a finite ``a0`` and a finite, non-negative ``P0``.

        Raises
        ------
        ValueError
            Also if a positivity state starts below zero: on the natural scale it must not, so its ``a0`` is
            likely an a-space value.
        """
        _check_common(ss, "Linear")
        if _concrete(ss.a0, ss.positivity):
            a0, positivity = np.asarray(ss.a0), np.asarray(ss.positivity, dtype=bool)
            negative = np.flatnonzero(positivity & (a0 < 0))
            if negative.size:
                raise ValueError(
                    f"Linear: positivity states {negative.tolist()} have a negative a0 {a0[negative].tolist()}; "
                    "the linear filter keeps positivity states on the natural scale, so they must start at or "
                    "above zero. Is this an a-space (EKF) state space?"
                )

    def prepare(self, prior: SspPrior | xr.Dataset) -> SspPrior | xr.Dataset:
        """Return ``prior`` as is: the linear filter runs on the natural scale."""
        return prior

    def filter(
        self, ss: StateSpace, y: jnp.ndarray, mask: jnp.ndarray | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run :func:`~bunobee.models.ssp.kalman_1d_st.kalman_filter_1d_st`; see :meth:`Filter.filter`.

        Returns
        -------
        tuple
            ``(lp, at, Pt)``: the log likelihood, and the filter's states and covariances as it returns them.
        """
        lp, at, Pt, *_ = kalman_filter_1d_st(logp=True, mask=mask, y=y, **_kernel_args(ss))
        return lp, at, Pt

    def smooth(
        self, ss: StateSpace, y: jnp.ndarray, mask: jnp.ndarray | None = None
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Run :func:`~bunobee.models.ssp.kalman_1d_st.kalman_rts_smoother_1d_st`; see :meth:`Filter.smooth`."""
        return kalman_rts_smoother_1d_st(mask=mask, y=y, **_kernel_args(ss))

    def natural(self, a: jnp.ndarray, positivity: jnp.ndarray) -> jnp.ndarray:
        """Return ``a``: the states are already on the natural scale."""
        return jnp.asarray(a)

    def forecast(
        self,
        idata: xr.Dataset,
        Z_future: np.ndarray,
        *,
        method: str = "replay",
        noise_embed: bool = False,
        transform_callback: Callable | None = None,
        seed: int = 0,
    ) -> xr.Dataset:
        """Forecast with :func:`~bunobee.models.ssp.forecast.forecast_ssp` and ``link="identity"``.

        See :meth:`Filter.forecast` for the arguments; ``method`` is ``"replay"`` or ``"filter"``. The walk floors
        the positivity states every step, as the filter does.

        Raises
        ------
        ValueError
            If ``idata.attrs`` records another ``link``: the posterior was not fitted by this filter.
        """
        _check_attrs(idata, "Linear", link=self.link)
        return forecast_ssp(
            idata,
            Z_future,
            method=method,
            link=self.link,
            noise_embed=noise_embed,
            transform_callback=transform_callback,
            seed=seed,
        )


def _kernel_args(ss: StateSpace) -> dict[str, jnp.ndarray | None]:
    """The keyword arguments a multi-series kernel takes from ``ss``, with ``P0`` expanded to a full matrix."""
    return {
        "a0": ss.a0,
        "P0": jnp.diag(ss.P0),
        "Z": ss.Z,
        "sigma_h": ss.sigma_h,
        "sigma_q": ss.sigma_q,
        "positivity": ss.positivity,
        "a_obs": ss.a_obs,
        "P_obs": ss.P_obs,
    }


def _concrete(*arrays: jnp.ndarray) -> bool:
    """Whether every array has values to check, i.e. none is a JAX tracer."""
    return not any(isinstance(x, jax.core.Tracer) for x in arrays)


def _check_common(ss: StateSpace, name: str) -> None:
    """The checks every built-in filter makes: a :class:`StateSpace`, a finite ``a0``, a finite ``P0 >= 0``."""
    if not isinstance(ss, StateSpace):
        raise TypeError(f"{name}: expected a StateSpace, got {type(ss).__name__}")
    if not _concrete(ss.a0, ss.P0):
        return
    if not np.isfinite(np.asarray(ss.a0)).all():
        raise ValueError(f"{name}: a0 must be finite, got {np.asarray(ss.a0).tolist()}")
    P0 = np.asarray(ss.P0)
    if not (np.isfinite(P0).all() and (P0 >= 0).all()):
        raise ValueError(f"{name}: P0 must be finite and non-negative, got {P0.tolist()}")


def _check_attrs(idata: xr.Dataset, name: str, **expected: object) -> None:
    """Raise if ``idata.attrs`` records a ``link`` / ``exponent`` other than the filter's own."""
    for key, value in expected.items():
        if key not in idata.attrs:
            continue
        recorded = idata.attrs[key]
        same = np.isclose(float(recorded), float(value)) if key == "exponent" else str(recorded) == value
        if not same:
            raise ValueError(
                f"{name}: idata.attrs[{key!r}] is {recorded!r} but this filter's {key} is {value!r}; the posterior "
                "was fitted by another filter. Forecast it with that filter."
            )
