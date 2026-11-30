"""Hierarchies of series: sum bottom-level forecast draws up the levels, then take their quantiles.

A forecast distribution at an aggregate level, e.g. per store or in total, comes from the bottom-level draws: sum
each draw over the series of a group, then take quantiles over the draws. The sums keep whatever correlation the
model's draws carry between series, which summing the bottom-level quantiles would not.

A :class:`Hierarchy` holds named :class:`Level` s, each a series → group index and the group labels, and is built
from a per-series table with :meth:`Hierarchy.from_frame`. :func:`aggregate_draws` sums ``(sample, time, series)``
draws, an array or the dataset ``SSP.predict`` returns, to ``(sample, time, group)``; :func:`draw_quantiles` takes
quantiles over ``sample``. :func:`level_scores` scores the draws against the actuals at every level: the pinball loss
of each quantile, optionally scaled and weighted as in M5's WSPL, and the coverage of each central interval.
:func:`reorder_draws` reorders each series' draws to the ranks of past windows (a Schaake shuffle), so the sums carry
the cross-series dependence seen in history and each series' own distribution is unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

SAMPLE_DIM = "sample"
SERIES_DIM = "series"
GROUP_DIM = "group"
DRAWS_VAR = "forecast_samples"
TOTAL_LABEL = "total"
LEVEL_DIM = "level"
QUANTILE_DIM = "quantile"
INTERVAL_DIM = "interval"
M5_QUANTILES = (0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995)
M5_INTERVALS = (0.5, 0.67, 0.95, 0.99)


@dataclass(frozen=True, eq=False)
class Level:
    """One level of a :class:`Hierarchy`: which group each bottom series sums into.

    Parameters
    ----------
    name : str
        Name of the level, e.g. ``"store"``.
    group_idx : np.ndarray
        Integer group of each bottom series, shape ``(n_series,)``, in ``[0, len(labels))``.
    labels : pd.Index
        Label of each group, in group order: a ``pd.MultiIndex`` named by the keys for a level of several keys.
    """

    name: str
    group_idx: np.ndarray
    labels: pd.Index
    _indicator: sparse.csr_array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        group_idx = np.asarray(self.group_idx)
        if group_idx.ndim != 1 or not np.issubdtype(group_idx.dtype, np.integer):
            raise ValueError(f"level {self.name!r}: group_idx must be a 1-D integer array, got {group_idx.dtype}")
        labels = self.labels if isinstance(self.labels, pd.Index) else pd.Index(self.labels)
        if group_idx.size and (group_idx.min() < 0 or group_idx.max() >= len(labels)):
            raise ValueError(f"level {self.name!r}: group_idx must lie in [0, {len(labels)}), one per label")
        n_series = group_idx.size
        indicator = sparse.csr_array(
            (np.ones(n_series), (np.arange(n_series), group_idx)), shape=(n_series, len(labels))
        )
        object.__setattr__(self, "group_idx", group_idx)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "_indicator", indicator)

    @property
    def n_series(self) -> int:
        """Number of bottom series."""
        return int(self.group_idx.size)

    @property
    def n_groups(self) -> int:
        """Number of groups."""
        return len(self.labels)

    def aggregate(self, draws: np.ndarray) -> np.ndarray:
        """Sum the last axis of ``draws``, one entry per bottom series, over the groups.

        Parameters
        ----------
        draws : np.ndarray
            Bottom-level values, shape ``(..., n_series)``.

        Returns
        -------
        np.ndarray
            Sum of each group's series, shape ``(..., n_groups)``, float64.
        """
        draws = np.asarray(draws, dtype=np.float64)
        if draws.ndim == 0 or draws.shape[-1] != self.n_series:
            raise ValueError(f"level {self.name!r}: expected a last axis of {self.n_series} series, got {draws.shape}")
        flat = draws.reshape(-1, self.n_series)
        return np.asarray(flat @ self._indicator).reshape(*draws.shape[:-1], self.n_groups)


@dataclass(frozen=True, eq=False)
class Hierarchy:
    """Named levels that group the same bottom series.

    Parameters
    ----------
    levels : Sequence[Level]
        The levels, in order. They must cover the same number of series and have distinct names.
    """

    levels: tuple[Level, ...]

    def __post_init__(self) -> None:
        levels = tuple(self.levels)
        if not levels:
            raise ValueError("a Hierarchy needs at least one level")
        names = [level.name for level in levels]
        if len(set(names)) != len(names):
            raise ValueError(f"level names must be distinct, got {names}")
        sizes = {level.name: level.n_series for level in levels}
        if len(set(sizes.values())) != 1:
            raise ValueError(f"every level must group the same series, got series counts {sizes}")
        object.__setattr__(self, "levels", levels)

    @classmethod
    def from_frame(cls, meta: pd.DataFrame, levels: Mapping[str, Sequence[str]]) -> Hierarchy:
        """Build a hierarchy from a per-series table.

        Parameters
        ----------
        meta : pd.DataFrame
            One row per bottom series, in the order of the draws' ``series`` axis.
        levels : Mapping[str, Sequence[str]]
            Level name → the columns of ``meta`` whose combinations are its groups, e.g.
            ``{"total": [], "store": ["store_id"], "group": ["store_id", "dept_id"]}``. A level with no columns is
            the total, one group labelled ``"total"``. Groups are sorted by their keys.

        Returns
        -------
        Hierarchy
            The levels, in the order of ``levels``.
        """
        n_series = len(meta)
        built = []
        for name, keys in levels.items():
            keys = list(keys)
            missing = [key for key in keys if key not in meta.columns]
            if missing:
                raise KeyError(f"level {name!r}: columns {missing} are not in meta")
            if not keys:
                built.append(Level(name, np.zeros(n_series, dtype=np.int64), pd.Index([TOTAL_LABEL])))
                continue
            grouped = meta.groupby(keys, sort=True, observed=True, dropna=False)
            group_idx = grouped.ngroup().to_numpy(dtype=np.int64)
            labels = grouped.size().index
            built.append(Level(name, group_idx, labels))
        return cls(tuple(built))

    @property
    def names(self) -> list[str]:
        """Names of the levels, in order."""
        return [level.name for level in self.levels]

    @property
    def n_series(self) -> int:
        """Number of bottom series."""
        return self.levels[0].n_series

    def __getitem__(self, name: str) -> Level:
        for level in self.levels:
            if level.name == name:
                return level
        raise KeyError(f"no level {name!r}; the levels are {self.names}")

    def __iter__(self) -> Iterator[Level]:
        return iter(self.levels)

    def __len__(self) -> int:
        return len(self.levels)


def aggregate_draws(
    draws: np.ndarray | xr.DataArray | xr.Dataset,
    hierarchy: Hierarchy,
    level: str | None = None,
) -> np.ndarray | xr.DataArray | dict[str, np.ndarray | xr.DataArray]:
    """Sum bottom-level draws over the groups of a level, draw by draw.

    Parameters
    ----------
    draws : np.ndarray | xr.DataArray | xr.Dataset
        Bottom-level draws: an array of shape ``(sample, time, series)`` (any leading shape; the series are the last
        axis), a ``DataArray`` with a ``series`` dim, or a dataset holding ``forecast_samples``, as ``SSP.predict``
        returns. The series are in the order of the rows ``hierarchy`` was built from.
    hierarchy : Hierarchy
        Groups of the bottom series.
    level : str | None
        The level to aggregate to, by default all of them.

    Returns
    -------
    np.ndarray | xr.DataArray | dict
        For an array, the sums of shape ``(sample, time, group)``; for a ``DataArray`` or dataset, a ``DataArray``
        whose ``series`` dim is replaced by a trailing ``group`` dim labelled with the level's groups. With
        ``level=None``, a dict of these keyed by level name, in the hierarchy's order.
    """
    if isinstance(draws, xr.Dataset):
        if DRAWS_VAR not in draws:
            raise KeyError(f"the dataset has no {DRAWS_VAR!r} variable; its variables are {list(draws.data_vars)}")
        draws = draws[DRAWS_VAR]
    if level is not None:
        return _aggregate_level(draws, hierarchy[level])
    return {lvl.name: _aggregate_level(draws, lvl) for lvl in hierarchy}


def _aggregate_level(draws: np.ndarray | xr.DataArray, level: Level) -> np.ndarray | xr.DataArray:
    """Sum ``draws`` over the groups of ``level``, keeping a ``DataArray``'s other dims and coords."""
    if not isinstance(draws, xr.DataArray):
        return level.aggregate(draws)
    if SERIES_DIM not in draws.dims:
        raise ValueError(f"the draws have no {SERIES_DIM!r} dim; their dims are {draws.dims}")
    draws = draws.transpose(..., SERIES_DIM)
    sums = level.aggregate(draws.values)
    dims = (*draws.dims[:-1], GROUP_DIM)
    coords = {name: coord for name, coord in draws.coords.items() if SERIES_DIM not in coord.dims}
    out = xr.DataArray(sums, dims=dims, coords=coords, name=draws.name)
    if isinstance(level.labels, pd.MultiIndex):
        return out.assign_coords(xr.Coordinates.from_pandas_multiindex(level.labels, GROUP_DIM))
    return out.assign_coords({GROUP_DIM: level.labels.to_numpy()})


def draw_quantiles(
    draws: np.ndarray | xr.DataArray | xr.Dataset, quantiles: float | Sequence[float]
) -> np.ndarray | xr.DataArray:
    """Quantiles of draws over the ``sample`` axis.

    Parameters
    ----------
    draws : np.ndarray | xr.DataArray | xr.Dataset
        Draws with the samples on the first axis, e.g. ``(sample, time, group)`` from :func:`aggregate_draws`; a
        ``DataArray`` with a ``sample`` dim; or a dataset holding ``forecast_samples``.
    quantiles : float | Sequence[float]
        Quantile levels in ``[0, 1]``.

    Returns
    -------
    np.ndarray | xr.DataArray
        For an array, ``np.quantile(draws, quantiles, axis=0)``: shape ``(quantile, ...)``, without the leading axis
        for a scalar ``quantiles``. For a ``DataArray`` or dataset, ``DataArray.quantile`` over ``sample``, with a
        leading ``quantile`` dim.
    """
    if isinstance(draws, xr.Dataset):
        if DRAWS_VAR not in draws:
            raise KeyError(f"the dataset has no {DRAWS_VAR!r} variable; its variables are {list(draws.data_vars)}")
        draws = draws[DRAWS_VAR]
    if isinstance(draws, xr.DataArray):
        if SAMPLE_DIM not in draws.dims:
            raise ValueError(f"the draws have no {SAMPLE_DIM!r} dim; their dims are {draws.dims}")
        return draws.quantile(quantiles, dim=SAMPLE_DIM)
    return np.quantile(np.asarray(draws), quantiles, axis=0)


def reorder_draws(
    draws: np.ndarray | xr.DataArray | xr.Dataset,
    template: np.ndarray | xr.DataArray,
    *,
    seed: int | None = 0,
) -> np.ndarray | xr.DataArray | xr.Dataset:
    """Reorder each series' draws to the ranks of a template, so their sums carry its cross-series dependence.

    This is the Schaake shuffle, an empirical copula. For each step and series the draws are sorted, and the draw
    at sample ``s`` becomes the one whose rank among the draws is the rank of ``template[s]`` among the template's
    samples at that step and series. Each series' draws at each step are the same values as before, so its forecast
    distribution is unchanged. Only which draws of different series and steps share a sample changes: it is now the
    template's, so the series rise and fall together across the samples as they did in the template, and the sums
    up a :class:`Hierarchy` spread as wide as that dependence makes them.

    A template is usually ``n_sample`` past windows of the actuals, each as long as the horizon: ``template[s, t, i]``
    is series ``i``'s value ``t`` steps into window ``s``.

    Parameters
    ----------
    draws : np.ndarray | xr.DataArray | xr.Dataset
        Bottom-level draws: an array of shape ``(sample, time, series)`` (any shape after ``sample``), a
        ``DataArray`` with a ``sample`` dim, or a dataset holding ``forecast_samples``, as ``SSP.predict``,
        ``DLT.predict`` and ``HierarchicalCount.predict`` return.
    template : np.ndarray | xr.DataArray
        Values whose ranks over the samples set the order, with the shape of ``draws``: an array shaped as the
        draws' array, or, for ``DataArray`` draws, as them with ``sample`` moved first and ``series`` last, e.g.
        ``(sample, time, series)``; or a ``DataArray`` with the draws' dims. Only its ranks matter, so it may be on
        any scale. It must be finite.
    seed : int | None
        Seed of the random order given to tied template values, e.g. the many zeros of count series. Breaking ties
        by window order would tie the series together through the windows alone. ``None`` draws a fresh order.

    Returns
    -------
    np.ndarray | xr.DataArray | xr.Dataset
        The reordered draws, of the type, shape and dims of ``draws``. A ``DataArray`` keeps its coords but those
        along ``sample`` other than ``sample`` itself, such as ``SeedEnsemble``'s ``fit_seed``, which no longer
        name the source of a draw. A dataset has its ``forecast_samples`` replaced and the same coords dropped.
    """
    if isinstance(draws, xr.Dataset):
        if DRAWS_VAR not in draws:
            raise KeyError(f"the dataset has no {DRAWS_VAR!r} variable; its variables are {list(draws.data_vars)}")
        reordered = reorder_draws(draws[DRAWS_VAR], template, seed=seed)
        return _drop_sample_coords(draws).assign({DRAWS_VAR: reordered})
    if isinstance(draws, xr.DataArray):
        if SAMPLE_DIM not in draws.dims:
            raise ValueError(f"the draws have no {SAMPLE_DIM!r} dim; their dims are {draws.dims}")
        last = (SERIES_DIM,) if SERIES_DIM in draws.dims else ()
        moved = draws.transpose(SAMPLE_DIM, ..., *last)
        if isinstance(template, xr.DataArray):
            if set(template.dims) != set(moved.dims):
                raise ValueError(f"the template must have the draws' dims {moved.dims}; got {template.dims}")
            template = template.transpose(*moved.dims)
        values = _schaake_shuffle(moved.values, template, seed)
        out = moved.copy(data=values)
        return _drop_sample_coords(out).transpose(*draws.dims)
    if isinstance(template, xr.DataArray):
        template = template.values
    return _schaake_shuffle(np.asarray(draws), template, seed)


def _schaake_shuffle(draws: np.ndarray, template: np.ndarray, seed: int | None) -> np.ndarray:
    """``draws`` sorted along axis 0 and placed at the ranks of ``template`` along it, ties broken at random."""
    template = np.asarray(template, dtype=np.float64)
    if draws.ndim < 1 or template.shape != draws.shape:
        raise ValueError(f"the template must have the draws' shape {draws.shape}; got {template.shape}")
    if not np.isfinite(template).all():
        raise ValueError("the template must be finite")
    tiebreak = np.random.default_rng(seed).random(template.shape)
    ranks = np.argsort(np.lexsort((tiebreak, template), axis=0), axis=0)
    return np.take_along_axis(np.sort(draws, axis=0), ranks, axis=0)


def _drop_sample_coords(obj: xr.DataArray | xr.Dataset) -> xr.DataArray | xr.Dataset:
    """``obj`` without its non-index coords along ``sample``."""
    stale = [name for name, coord in obj.coords.items() if SAMPLE_DIM in coord.dims and name != SAMPLE_DIM]
    return obj.drop_vars(stale)


def level_scores(
    draws: np.ndarray | xr.DataArray | xr.Dataset,
    actual: np.ndarray | xr.DataArray,
    hierarchy: Hierarchy,
    quantiles: Sequence[float] = M5_QUANTILES,
    *,
    intervals: Sequence[float] = M5_INTERVALS,
    history: np.ndarray | xr.DataArray | None = None,
    weights: np.ndarray | None = None,
) -> xr.Dataset:
    """Score bottom-level forecast draws at every level of a hierarchy, by pinball loss and interval coverage.

    At each level the draws and the actuals are summed over the groups (:func:`aggregate_draws`) and the quantiles are
    taken over the draws (:func:`draw_quantiles`). For a quantile level ``q``, the pinball loss of a quantile ``Q``
    and an actual ``y`` is ``q * (y - Q)`` when ``y >= Q`` and ``(1 - q) * (Q - y)`` otherwise; a group's loss is its
    mean over the forecast steps, divided by the group's naive scale when ``history`` is given. The level's score is
    the weighted mean of its groups' losses, by ``weights`` summed to the groups, or the plain mean. With ``history``
    and ``weights`` (e.g. each series' dollar sales over the last 28 days), this is M5's scaled pinball loss: the mean
    over ``quantile`` is a level's WSPL, and the mean over both dims is M5's WSPL.

    The coverage of a central interval ``c`` is the fraction of the (step, group) cells of a level whose actual lies
    in ``[Q((1 - c) / 2), Q((1 + c) / 2)]``, ends included; it is not weighted.

    Parameters
    ----------
    draws : np.ndarray | xr.DataArray | xr.Dataset
        Bottom-level draws: an array of shape ``(sample, time, series)`` (any shape between ``sample`` and
        ``series``), a ``DataArray`` with ``sample`` and ``series`` dims, or a dataset holding ``forecast_samples``, as
        ``SSP.predict``, ``DLT.predict`` and ``HierarchicalCount.predict`` return. The series are in the order of the
        rows ``hierarchy`` was built from.
    actual : np.ndarray | xr.DataArray
        The actuals of the bottom series over the forecast steps: the draws' shape without ``sample``, e.g.
        ``(time, series)``, or a ``DataArray`` with the same dims as the draws but ``sample``. Steps are matched by
        position, not by their coordinate labels.
    hierarchy : Hierarchy
        Groups of the bottom series. Every level is scored, in the hierarchy's order.
    quantiles : Sequence[float]
        Quantile levels in ``[0, 1]`` to score by pinball loss, by default M5's nine.
    intervals : Sequence[float]
        Widths in ``[0, 1]`` of the central intervals to score by coverage, by default M5's ``0.5, 0.67, 0.95,
        0.99``.
    history : np.ndarray | xr.DataArray | None
        In-sample actuals of the bottom series, ``(n_history, series)``, before the forecast steps. When given, each
        group's loss is divided by the mean absolute one-step change of its summed history, counted from its first
        nonzero value, as in M5. ``None``, the default, leaves the loss unscaled.
    weights : np.ndarray | None
        Non-negative weight of each bottom series, ``(series,)``. A group's weight is the sum of its series'
        weights, normalised to sum to one over the level. ``None``, the default, weighs a level's groups equally.

    Returns
    -------
    xr.Dataset
        ``pinball`` with dims ``(level, quantile)`` and ``coverage`` with dims ``(level, interval)``: one row per
        level and quantile or interval. ``ds["pinball"].to_pandas()`` gives a level × quantile table. The attrs
        ``scaled`` and ``weighted`` record whether ``history`` and ``weights`` were given.
    """
    draws, actual = _draws_and_actual(draws, actual)
    n_series = hierarchy.n_series
    if draws.shape[-1] != n_series:
        raise ValueError(f"expected a last axis of {n_series} series, got draws of shape {draws.shape}")
    quantiles = _probabilities(quantiles, "quantiles")
    intervals = _probabilities(intervals, "intervals")
    if history is not None:
        history = _history(history, n_series)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (n_series,) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError(f"weights must be finite and non-negative with shape {(n_series,)}, got {weights.shape}")

    n_quantiles, n_intervals = len(quantiles), len(intervals)
    probs = np.concatenate([quantiles, (1.0 - intervals) / 2.0, (1.0 + intervals) / 2.0])
    taus = quantiles.reshape(-1, *([1] * actual.ndim))
    pinball = np.empty((len(hierarchy), n_quantiles))
    coverage = np.empty((len(hierarchy), n_intervals))
    for i, level in enumerate(hierarchy):
        truth = level.aggregate(actual)
        q = np.quantile(level.aggregate(draws), probs, axis=0)
        error = truth - q[:n_quantiles]
        loss = np.maximum(taus * error, (taus - 1.0) * error).reshape(n_quantiles, -1, level.n_groups).mean(axis=1)
        if history is not None:
            loss = loss / _naive_scale(level, history)
        pinball[i] = loss @ _group_weights(level, weights)
        lower, upper = q[n_quantiles : n_quantiles + n_intervals], q[n_quantiles + n_intervals :]
        coverage[i] = ((lower <= truth) & (truth <= upper)).reshape(n_intervals, -1).mean(axis=1)

    return xr.Dataset(
        {"pinball": ((LEVEL_DIM, QUANTILE_DIM), pinball), "coverage": ((LEVEL_DIM, INTERVAL_DIM), coverage)},
        coords={LEVEL_DIM: hierarchy.names, QUANTILE_DIM: quantiles, INTERVAL_DIM: intervals},
        attrs={"scaled": history is not None, "weighted": weights is not None},
    )


def _draws_and_actual(
    draws: np.ndarray | xr.DataArray | xr.Dataset, actual: np.ndarray | xr.DataArray
) -> tuple[np.ndarray, np.ndarray]:
    """``(sample, ..., series)`` draws and ``(..., series)`` actuals as float64 arrays, with matching shapes."""
    if isinstance(draws, xr.Dataset):
        if DRAWS_VAR not in draws:
            raise KeyError(f"the dataset has no {DRAWS_VAR!r} variable; its variables are {list(draws.data_vars)}")
        draws = draws[DRAWS_VAR]
    if isinstance(draws, xr.DataArray):
        missing = [dim for dim in (SAMPLE_DIM, SERIES_DIM) if dim not in draws.dims]
        if missing:
            raise ValueError(f"the draws have no {missing} dims; their dims are {draws.dims}")
        draws = draws.transpose(SAMPLE_DIM, ..., SERIES_DIM)
        if isinstance(actual, xr.DataArray):
            dims = draws.dims[1:]
            if set(actual.dims) != set(dims):
                raise ValueError(f"the actuals must have the draws' dims but {SAMPLE_DIM!r}, {dims}; got {actual.dims}")
            actual = actual.transpose(*dims)
        draws = draws.values
    elif isinstance(actual, xr.DataArray):
        actual = actual.transpose(..., SERIES_DIM) if SERIES_DIM in actual.dims else actual
    draws = np.asarray(draws, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if draws.ndim < 2:
        raise ValueError(f"the draws need a sample and a series axis, got shape {draws.shape}")
    if actual.shape != draws.shape[1:]:
        raise ValueError(
            f"the actuals must have the draws' shape without the sample axis, {draws.shape[1:]}; " f"got {actual.shape}"
        )
    if not np.isfinite(actual).all():
        raise ValueError("the actuals must be finite")
    return draws, actual


def _probabilities(values: float | Sequence[float], name: str) -> np.ndarray:
    """``values`` as a 1-D float64 array, each in ``[0, 1]``."""
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if values.ndim != 1 or not ((values >= 0.0) & (values <= 1.0)).all():
        raise ValueError(f"{name} must be a sequence of levels in [0, 1], got {values.tolist()}")
    return values


def _history(history: np.ndarray | xr.DataArray, n_series: int) -> np.ndarray:
    """The in-sample actuals as a finite ``(n_history, n_series)`` float64 array."""
    if isinstance(history, xr.DataArray) and SERIES_DIM in history.dims:
        history = history.transpose(..., SERIES_DIM)
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2 or history.shape[1] != n_series or len(history) < 2:
        raise ValueError(f"history must have shape (n_history >= 2, {n_series}), got {history.shape}")
    if not np.isfinite(history).all():
        raise ValueError("history must be finite")
    return history


def _naive_scale(level: Level, history: np.ndarray) -> np.ndarray:
    """Mean absolute one-step change of each group's summed history from its first nonzero value, as in M5."""
    sums = level.aggregate(history)
    first = np.argmax(sums != 0.0, axis=0)
    counted = np.arange(1, len(sums))[:, None] > first[None, :]
    n_counted = counted.sum(axis=0)
    scale = (np.abs(np.diff(sums, axis=0)) * counted).sum(axis=0) / np.maximum(n_counted, 1)
    flat = (scale <= 0.0) | (n_counted == 0)
    if flat.any():
        labels = list(level.labels[np.flatnonzero(flat)[:5]])
        raise ValueError(f"level {level.name!r}: the history of groups {labels} never changes, so it cannot scale them")
    return scale


def _group_weights(level: Level, weights: np.ndarray | None) -> np.ndarray:
    """Each group's share of ``weights``, summed over its series; equal shares when ``weights`` is ``None``."""
    if weights is None:
        return np.full(level.n_groups, 1.0 / level.n_groups)
    totals = level.aggregate(weights)
    if totals.sum() <= 0.0:
        raise ValueError(f"level {level.name!r}: the weights sum to zero")
    return totals / totals.sum()
