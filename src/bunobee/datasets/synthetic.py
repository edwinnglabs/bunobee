"""Small seeded panels with a known truth, for the example notebooks and recovery checks.

:func:`make_ssp_panel` builds the inputs :class:`~bunobee.models.ssp.SSP` takes (``y``, ``Z`` and a matching prior),
and :func:`make_count_panel` those :class:`~bunobee.models.count.HierarchicalCount` takes (counts, a hierarchy frame
and covariates). Each also returns the forecast days that follow the training ones and the parameters it drew the
data from. The same arguments, seed included, give the same panel.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from bunobee.hierarchy import Hierarchy

__all__ = ["CountPanel", "SspPanel", "make_count_panel", "make_ssp_panel"]

#: The scale of a ``Beta(2, 10)`` ``sigma_q`` prior is this many times its truth, so the truth is the prior mean.
_SIGMA_Q_SCALE_PER_DRIFT = 6.0

#: The smallest ``sigma_q`` prior scale, for a state that does not drift.
_MIN_SIGMA_Q_SCALE = 0.02

#: The days of a week, for the weekday pattern of the count panel.
_WEEK = 7


# ---------------------------------------------------------------------------------------------------------------------
# SSP
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SspPanel:
    """A panel for :class:`~bunobee.models.ssp.SSP` and the truth it was drawn from; see :func:`make_ssp_panel`.

    Attributes
    ----------
    y : np.ndarray
        Training observations, ``(n_steps, n_series)``.
    Z : np.ndarray
        Training design, ``(n_steps, n_series, n_states)``: a column of ones for the level, then the regressors.
    y_future : np.ndarray
        Observations of the forecast steps, ``(horizon, n_series)``.
    Z_future : np.ndarray
        Design of the forecast steps, ``(horizon, n_series, n_states)``.
    prior : xr.Dataset
        A natural-scale prior that :class:`~bunobee.models.ssp.SSP` takes as it is: ``a0``, ``P0``, ``positivity``
        and a per-state ``Beta`` ``sigma_q`` block, over the ``state`` coord.
    states : np.ndarray
        The true states on the natural scale over the training and forecast steps, ``(n_steps + horizon,
        n_states)``: the level, then the regressors' coefficients.
    sigma_h : np.ndarray
        The true observation noise of each series, ``(n_series,)``.
    sigma_q : np.ndarray
        The true natural-scale process noise of each state, ``(n_states,)``.
    state_names : tuple[str, ...]
        ``("level", *regressors)``, the ``state`` coord of the prior.
    """

    y: np.ndarray
    Z: np.ndarray
    y_future: np.ndarray
    Z_future: np.ndarray
    prior: xr.Dataset
    states: np.ndarray
    sigma_h: np.ndarray
    sigma_q: np.ndarray
    state_names: tuple[str, ...]

    @property
    def n_steps(self) -> int:
        """Number of training steps."""
        return int(self.y.shape[0])

    @property
    def horizon(self) -> int:
        """Number of forecast steps."""
        return int(self.y_future.shape[0])


def make_ssp_panel(
    n_steps: int = 80,
    n_series: int = 3,
    horizon: int = 12,
    *,
    regressors: Sequence[str] = ("spend",),
    level: float = 1.0,
    coefs: float | Sequence[float] = 0.5,
    level_drift: float = 0.02,
    coef_drift: float | Sequence[float] = 0.0,
    noise: float | Sequence[float] = 0.1,
    seed: int = 0,
) -> SspPanel:
    """A seeded panel of series sharing a drifting level and positive regressor effects, with its truth.

    The model is the one :class:`~bunobee.models.ssp.SSP` fits::

        y[t, j] = level[t] + sum_k x[t, j, k] * coef[t, k] + eps[t, j]      eps[t, j] ~ N(0, noise[j]**2)

    The level is a random walk from ``level`` with steps ``N(0, level_drift**2)``. Coefficient ``k`` starts at
    ``coefs[k]`` and walks on the log scale with steps ``N(0, (coef_drift[k] / coefs[k])**2)``, so it stays positive
    and its natural-scale steps have a standard deviation near ``coef_drift[k]``; ``coef_drift=0`` keeps it constant.
    The regressors ``x`` are ``Uniform(0.5, 1.5)``, drawn per step, series and regressor.

    The prior is centred on the true level at the first step and on half the true coefficients, with a natural-scale
    standard deviation of ``0.5**0.5`` for the level and of the prior mean for a coefficient, so the fit has to learn
    them. The coefficients are positivity states. Its ``sigma_q`` block is ``Beta(2, 10)`` times a scale of six times
    the state's drift (at least 0.02), so the true drift is the prior mean.

    Parameters
    ----------
    n_steps : int
        Training steps, by default 80; at least 2.
    n_series : int
        Series, by default 3.
    horizon : int
        Forecast steps after the training ones, by default 12; may be 0.
    regressors : Sequence[str]
        Names of the regressors, by default ``("spend",)``; they name the states after ``"level"``. May be empty.
    level : float
        The level at the first step, by default 1.0.
    coefs : float | Sequence[float]
        The coefficients at the first step, one per regressor or one for all, by default 0.5; positive.
    level_drift : float
        Standard deviation of the level's steps, by default 0.02; non-negative.
    coef_drift : float | Sequence[float]
        Natural-scale standard deviation of the coefficients' steps, one per regressor or one for all, by default 0.0
        (constant coefficients); non-negative.
    noise : float | Sequence[float]
        Observation noise of each series, or one for all, by default 0.1; positive.
    seed : int
        Seed of the ``numpy`` generator, by default 0.

    Returns
    -------
    SspPanel
        The training and forecast ``y`` and ``Z``, the prior and the truth.

    Raises
    ------
    ValueError
        If a size or a parameter is out of range, or a per-regressor or per-series parameter has the wrong length.

    Examples
    --------
    >>> from bunobee.datasets import make_ssp_panel
    >>> panel = make_ssp_panel(seed=0)
    >>> panel.y.shape, panel.Z.shape, panel.Z_future.shape
    ((80, 3), (80, 3, 2), (12, 3, 2))
    >>> SSP(panel.prior).fit(panel.y, panel.Z).predict(panel.Z_future)  # doctest: +SKIP
    """
    _check_size("n_steps", n_steps, 2)
    _check_size("n_series", n_series, 1)
    _check_size("horizon", horizon, 0)
    regressors = tuple(str(name) for name in regressors)
    state_names = ("level", *regressors)
    if len(set(state_names)) != len(state_names):
        raise ValueError(f"regressors must be distinct and not 'level', got {regressors}")
    n_regressors, n_states = len(regressors), len(state_names)
    coefs = _per("coefs", coefs, n_regressors)
    coef_drift = _per("coef_drift", coef_drift, n_regressors)
    noise = _per("noise", noise, n_series)
    if not (coefs > 0).all():
        raise ValueError(f"coefs must be positive, got {coefs}")
    if not (np.isfinite(level) and level_drift >= 0 and (coef_drift >= 0).all()):
        raise ValueError(f"level must be finite and the drifts non-negative, got {level}, {level_drift}, {coef_drift}")
    if not (noise > 0).all():
        raise ValueError(f"noise must be positive, got {noise}")

    rng = np.random.default_rng(seed)
    total = n_steps + horizon
    level_path = level + _walk(rng, total, np.array([level_drift]))[:, 0]
    coef_path = coefs * np.exp(_walk(rng, total, coef_drift / coefs))
    states = np.concatenate([level_path[:, None], coef_path], axis=1)
    x = rng.uniform(0.5, 1.5, size=(total, n_series, n_regressors))
    Z = np.concatenate([np.ones((total, n_series, 1)), x], axis=-1)
    y = np.einsum("tjs,ts->tj", Z, states) + rng.normal(size=(total, n_series)) * noise

    a0 = np.concatenate([[level], 0.5 * coefs])
    drift = np.concatenate([[level_drift], coef_drift])
    prior = xr.Dataset(
        {
            "a0": (("state",), a0),
            "P0": (("state",), np.concatenate([[0.5], a0[1:] ** 2])),
            "positivity": (("state",), np.arange(n_states) > 0),
            "sigma_q_alpha_prior": (("state",), np.full(n_states, 2.0)),
            "sigma_q_beta_prior": (("state",), np.full(n_states, 10.0)),
            "sigma_q_scale_prior": (("state",), np.maximum(_SIGMA_Q_SCALE_PER_DRIFT * drift, _MIN_SIGMA_Q_SCALE)),
        },
        coords={"state": list(state_names)},
    ).assign_attrs(sigma_q_family="beta")

    return SspPanel(
        y=y[:n_steps],
        Z=Z[:n_steps],
        y_future=y[n_steps:],
        Z_future=Z[n_steps:],
        prior=prior,
        states=states,
        sigma_h=noise,
        sigma_q=drift,
        state_names=state_names,
    )


# ---------------------------------------------------------------------------------------------------------------------
# HierarchicalCount
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CountPanel:
    """A count panel for :class:`~bunobee.models.count.HierarchicalCount` and its truth; see :func:`make_count_panel`.

    Attributes
    ----------
    y : pd.DataFrame
        Training counts, ``(n_obs, n_series)``, indexed by ``date`` with a column per ``series_id``.
    y_future : pd.DataFrame
        Counts of the forecast days, ``(horizon, n_series)``, laid out as ``y``.
    meta : pd.DataFrame
        The hierarchy frame, one row per series in the order of ``y``'s columns: ``series_id``, ``store`` and
        ``dept``.
    covariates : dict[str, np.ndarray]
        The training covariates: ``"weekday"``, ``(n_obs,)`` integers in ``[0, 7)`` (Monday is 0), and ``"promo"``,
        ``(n_obs, n_series)`` zeros and ones.
    covariates_future : dict[str, np.ndarray]
        The covariates of the forecast days, by the same keys, ``(horizon,)`` or ``(horizon, n_series)``.
    level : np.ndarray
        The true log level of each series, ``(n_series,)``.
    weekday : np.ndarray
        The true zero-sum weekday pattern of each department on the log scale, ``(n_depts, 7)``, by ``weekday``.
    promo : np.ndarray
        The true log-scale effect of a promotion in each store, ``(n_stores,)``.
    mean : np.ndarray
        The true mean count over the training and forecast days, ``(n_obs + horizon, n_series)``.
    concentration : float
        The true concentration of the ``NegBin2`` counts; the variance is ``mean + mean**2 / concentration``.
    """

    y: pd.DataFrame
    y_future: pd.DataFrame
    meta: pd.DataFrame
    covariates: dict[str, np.ndarray]
    covariates_future: dict[str, np.ndarray]
    level: np.ndarray
    weekday: np.ndarray
    promo: np.ndarray
    mean: np.ndarray
    concentration: float

    @property
    def hierarchy(self) -> Hierarchy:
        """The hierarchy of ``meta``: levels ``"total"``, ``"store"``, ``"dept"`` and ``"group"`` (store and dept)."""
        return Hierarchy.from_frame(
            self.meta, {"total": [], "store": ["store"], "dept": ["dept"], "group": ["store", "dept"]}
        )


def make_count_panel(
    n_stores: int = 2,
    n_depts: int = 2,
    per_group: int = 5,
    n_obs: int = 168,
    horizon: int = 28,
    *,
    level_range: tuple[float, float] = (4.0, 20.0),
    weekday_scale: float = 0.3,
    promo_effect: float = 0.4,
    promo_rate: float = 0.1,
    concentration: float = 10.0,
    start: str = "2024-01-01",
    seed: int = 0,
) -> CountPanel:
    """A seeded panel of daily negative binomial counts over stores and departments, with its truth.

    Each of the ``n_stores * n_depts`` store-department groups holds ``per_group`` series. The mean of series ``i``
    in store ``s`` and department ``d`` on day ``t`` is::

        mean[t, i] = exp(level[i] + weekday[d, weekday(t)] + promo[s] * on_promo[t, i])

    where ``level[i]`` is the log of a ``Uniform(*level_range)`` draw, ``weekday[d]`` is a zero-sum pattern of
    ``Normal(0, weekday_scale)`` draws, ``promo[s]`` is ``promo_effect`` times a ``Uniform(0.5, 1.5)`` draw and a
    series is on promotion on a day with probability ``promo_rate``. The counts are ``NegBin2(mean,
    concentration)``.

    :class:`~bunobee.models.count.HierarchicalCount` reads the truth with
    ``Seasonal(7, pool_by="dept", index="weekday")`` and ``Regressor("promo", pool_by="store")`` over
    ``panel.hierarchy``; its default fit, with no components, still runs on ``panel.y`` alone.

    Parameters
    ----------
    n_stores, n_depts : int
        Stores and departments, by default 2 each.
    per_group : int
        Series per store-department group, by default 5.
    n_obs : int
        Training days, by default 168 (24 weeks).
    horizon : int
        Forecast days after the training ones, by default 28; may be 0.
    level_range : tuple[float, float]
        Range of the series' mean counts before the weekday and promotion effects, by default ``(4, 20)``.
    weekday_scale : float
        Scale of the weekday pattern on the log scale, by default 0.3; non-negative.
    promo_effect : float
        Typical log-scale effect of a promotion, by default 0.4.
    promo_rate : float
        Chance that a series is on promotion on a day, by default 0.1; in ``[0, 1]``.
    concentration : float
        Concentration of the counts, by default 10; positive. Larger is closer to Poisson.
    start : str
        The first training day, by default ``"2024-01-01"``.
    seed : int
        Seed of the ``numpy`` generator, by default 0.

    Returns
    -------
    CountPanel
        The training and forecast counts and covariates, the hierarchy frame and the truth.

    Raises
    ------
    ValueError
        If a size or a parameter is out of range.

    Examples
    --------
    >>> from bunobee.datasets import make_count_panel
    >>> panel = make_count_panel(seed=0)
    >>> panel.y.shape, panel.y_future.shape, panel.hierarchy.names
    ((168, 20), (28, 20), ['total', 'store', 'dept', 'group'])
    >>> HierarchicalCount().fit(panel.y).predict(horizon=panel.y_future.shape[0])  # doctest: +SKIP
    """
    for name, value, low in (("n_stores", n_stores, 1), ("n_depts", n_depts, 1), ("per_group", per_group, 1)):
        _check_size(name, value, low)
    _check_size("n_obs", n_obs, 1)
    _check_size("horizon", horizon, 0)
    low, high = level_range
    if not 0 < low <= high:
        raise ValueError(f"level_range must be (low, high) with 0 < low <= high, got {level_range}")
    if not (weekday_scale >= 0 and np.isfinite(promo_effect) and 0 <= promo_rate <= 1 and concentration > 0):
        raise ValueError(
            "weekday_scale must be non-negative, promo_effect finite, promo_rate in [0, 1] and concentration "
            f"positive, got {weekday_scale}, {promo_effect}, {promo_rate}, {concentration}"
        )

    rng = np.random.default_rng(seed)
    n_series = n_stores * n_depts * per_group
    store = np.repeat(np.arange(n_stores), n_depts * per_group)
    dept = np.tile(np.repeat(np.arange(n_depts), per_group), n_stores)
    series_id = [f"S{s}_D{d}_{k}" for s, d, k in zip(store, dept, np.tile(np.arange(per_group), n_stores * n_depts))]
    meta = pd.DataFrame({"series_id": series_id, "store": [f"S{s}" for s in store], "dept": [f"D{d}" for d in dept]})

    total = n_obs + horizon
    dates = pd.date_range(start, periods=total, freq="D", name="date")
    day = dates.dayofweek.to_numpy()
    level = np.log(rng.uniform(low, high, n_series))
    weekday = rng.normal(0.0, weekday_scale, (n_depts, _WEEK))
    weekday -= weekday.mean(axis=1, keepdims=True)
    promo = promo_effect * rng.uniform(0.5, 1.5, n_stores)
    on_promo = (rng.uniform(size=(total, n_series)) < promo_rate).astype(float)

    mean = np.exp(level[None, :] + weekday[dept][:, day].T + promo[store][None, :] * on_promo)
    counts = rng.negative_binomial(concentration, concentration / (concentration + mean)).astype(np.int64)
    frame = pd.DataFrame(counts, index=dates, columns=pd.Index(series_id, name="series_id"))

    return CountPanel(
        y=frame.iloc[:n_obs],
        y_future=frame.iloc[n_obs:],
        meta=meta,
        covariates={"weekday": day[:n_obs], "promo": on_promo[:n_obs]},
        covariates_future={"weekday": day[n_obs:], "promo": on_promo[n_obs:]},
        level=level,
        weekday=weekday,
        promo=promo,
        mean=mean,
        concentration=float(concentration),
    )


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------


def _check_size(name: str, value: int, low: int) -> None:
    if not (isinstance(value, (int, np.integer)) and value >= low):
        raise ValueError(f"{name} must be an int of at least {low}, got {value!r}")


def _per(name: str, value: float | Sequence[float], n: int) -> np.ndarray:
    """``value`` as a float array of ``n``: a scalar repeated, or a sequence of exactly ``n``."""
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        return np.full(n, float(values))
    if values.shape != (n,):
        raise ValueError(f"{name} must be a scalar or have {n} entries, got shape {values.shape}")
    return values


def _walk(rng: np.random.Generator, n_steps: int, scale: np.ndarray) -> np.ndarray:
    """Random walks from 0 with steps ``N(0, scale**2)``, ``(n_steps, len(scale))``; the first step is 0."""
    steps = rng.normal(size=(n_steps, scale.size)) * scale
    steps[0] = 0.0
    return np.cumsum(steps, axis=0)
