"""Tests of :mod:`bunobee.hierarchy`: building levels, summing draws up them, and their quantiles.

The sums are checked against a per-draw ``pandas`` ``groupby`` on a long table, and the quantiles against
``np.quantile``. The scores of :func:`level_scores` are checked against a hand computation on a two-series toy panel.
The draws reordered by :func:`reorder_draws` are checked to keep each series' values and take a correlated template's
ranks, so the total spreads and scores as the template's dependence implies. The last test feeds the dataset
``SSP.predict`` returns straight into :func:`aggregate_draws`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from bunobee import Hierarchy, Level, aggregate_draws, draw_quantiles, level_scores, reorder_draws
from bunobee.models.ssp import SSP, Linear

N_SAMPLE, N_TIME = 7, 5
LEVELS = {"total": [], "store": ["store_id"], "dept": ["dept_id"], "store_dept": ["store_id", "dept_id"]}
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    """Six bottom series over two stores and three departments, in a shuffled order."""
    return pd.DataFrame(
        {
            "store_id": ["S2", "S1", "S1", "S2", "S1", "S2"],
            "dept_id": ["D3", "D1", "D2", "D1", "D3", "D3"],
        }
    )


@pytest.fixture(scope="module")
def draws(meta) -> np.ndarray:
    """``(sample, time, series)`` draws whose series are correlated within a draw."""
    rng = np.random.default_rng(0)
    common = rng.normal(size=(N_SAMPLE, N_TIME, 1))
    return 10.0 + common + rng.normal(size=(N_SAMPLE, N_TIME, len(meta)))


@pytest.fixture(scope="module")
def hierarchy(meta) -> Hierarchy:
    return Hierarchy.from_frame(meta, LEVELS)


def _groupby_sums(draws: np.ndarray, meta: pd.DataFrame, keys: list[str]) -> np.ndarray:
    """Per-draw, per-time ``groupby`` sum over a long table, as ``(sample, time, group)`` with sorted groups."""
    n_sample, n_time, n_series = draws.shape
    long = pd.DataFrame(
        {
            "sample": np.repeat(np.arange(n_sample), n_time * n_series),
            "time": np.tile(np.repeat(np.arange(n_time), n_series), n_sample),
            "value": draws.ravel(),
        }
    )
    for key in keys:
        long[key] = np.tile(meta[key].to_numpy(), n_sample * n_time)
    sums = long.groupby(["sample", "time", *keys], sort=True)["value"].sum()
    return sums.to_numpy().reshape(n_sample, n_time, -1)


class TestFromFrame:
    def test_levels_and_groups(self, hierarchy, meta):
        assert hierarchy.names == list(LEVELS)
        assert hierarchy.n_series == len(meta)
        assert [level.n_groups for level in hierarchy] == [1, 2, 3, 5]
        assert list(hierarchy["total"].labels) == ["total"]
        np.testing.assert_array_equal(hierarchy["total"].group_idx, np.zeros(len(meta)))
        assert list(hierarchy["store"].labels) == ["S1", "S2"]
        np.testing.assert_array_equal(hierarchy["store"].group_idx, [1, 0, 0, 1, 0, 1])
        assert isinstance(hierarchy["store_dept"].labels, pd.MultiIndex)
        assert list(hierarchy["store_dept"].labels.names) == ["store_id", "dept_id"]

    def test_groups_are_the_observed_combinations(self, hierarchy, meta):
        level = hierarchy["store_dept"]
        expected = sorted(set(zip(meta["store_id"], meta["dept_id"], strict=True)))
        assert list(level.labels) == expected
        for series, group in enumerate(level.group_idx):
            assert level.labels[group] == (meta["store_id"][series], meta["dept_id"][series])

    def test_unknown_column(self, meta):
        with pytest.raises(KeyError, match="not in meta"):
            Hierarchy.from_frame(meta, {"region": ["region_id"]})

    def test_unknown_level(self, hierarchy):
        with pytest.raises(KeyError, match="no level 'region'"):
            hierarchy["region"]

    def test_levels_must_group_the_same_series(self):
        with pytest.raises(ValueError, match="same series"):
            Hierarchy((Level("a", np.zeros(3, dtype=int), pd.Index(["x"])), Level("b", np.zeros(4, dtype=int), ["x"])))

    def test_level_names_must_be_distinct(self):
        level = Level("a", np.zeros(3, dtype=int), pd.Index(["x"]))
        with pytest.raises(ValueError, match="distinct"):
            Hierarchy((level, level))

    def test_group_index_out_of_range(self):
        with pytest.raises(ValueError, match="must lie in"):
            Level("a", np.array([0, 1, 2]), pd.Index(["x", "y"]))

    def test_frozen(self, hierarchy):
        with pytest.raises(AttributeError):
            hierarchy.levels = ()


class TestAggregateDraws:
    @pytest.mark.parametrize("name", list(LEVELS))
    def test_matches_a_per_draw_groupby_sum(self, draws, meta, hierarchy, name):
        sums = aggregate_draws(draws, hierarchy, level=name)
        assert sums.shape == (N_SAMPLE, N_TIME, hierarchy[name].n_groups)
        if LEVELS[name]:
            np.testing.assert_allclose(sums, _groupby_sums(draws, meta, LEVELS[name]))

    def test_total_is_the_sum_over_all_series(self, draws, hierarchy):
        total = aggregate_draws(draws, hierarchy, level="total")
        np.testing.assert_allclose(total[..., 0], draws.sum(axis=-1))

    def test_all_levels(self, draws, hierarchy):
        out = aggregate_draws(draws, hierarchy)
        assert list(out) == hierarchy.names
        for name, sums in out.items():
            np.testing.assert_array_equal(sums, aggregate_draws(draws, hierarchy, level=name))

    def test_data_array_keeps_dims_and_labels_the_groups(self, draws, hierarchy):
        da = xr.DataArray(
            draws, dims=("sample", "time", "series"), coords={"time": pd.date_range("2026-01-01", periods=N_TIME)}
        )
        store = aggregate_draws(da.transpose("series", "sample", "time"), hierarchy, level="store")
        assert store.dims == ("sample", "time", "group")
        assert list(store["group"].values) == ["S1", "S2"]
        assert store["time"].equals(da["time"])
        np.testing.assert_allclose(store.values, aggregate_draws(draws, hierarchy, level="store"))

        store_dept = aggregate_draws(da, hierarchy, level="store_dept")
        assert list(store_dept["store_id"].values) == ["S1", "S1", "S1", "S2", "S2"]
        np.testing.assert_array_equal(
            store_dept["store_id"].values, hierarchy["store_dept"].labels.get_level_values("store_id")
        )

    def test_wrong_number_of_series(self, draws, hierarchy):
        with pytest.raises(ValueError, match="6 series"):
            aggregate_draws(draws[..., :-1], hierarchy, level="store")

    def test_dataset_without_forecast_samples(self, hierarchy):
        with pytest.raises(KeyError, match="forecast_samples"):
            aggregate_draws(xr.Dataset({"mu_samples": (("sample",), np.zeros(2))}), hierarchy)


class TestDrawQuantiles:
    def test_matches_np_quantile(self, draws, hierarchy):
        sums = aggregate_draws(draws, hierarchy, level="store_dept")
        np.testing.assert_array_equal(draw_quantiles(sums, QUANTILES), np.quantile(sums, QUANTILES, axis=0))
        np.testing.assert_array_equal(draw_quantiles(sums, 0.5), np.quantile(sums, 0.5, axis=0))

    def test_data_array_quantiles_over_sample(self, draws, hierarchy):
        da = xr.DataArray(draws, dims=("sample", "time", "series"))
        sums = aggregate_draws(da, hierarchy, level="store")
        q = draw_quantiles(sums.transpose("group", "time", "sample"), QUANTILES)
        assert q.dims == ("quantile", "group", "time")
        np.testing.assert_allclose(
            q.transpose("quantile", "time", "group").values, np.quantile(sums.values, QUANTILES, axis=0)
        )


@pytest.fixture(scope="module")
def toy() -> tuple[np.ndarray, np.ndarray, Hierarchy]:
    """Draws ``(sample, time, series)`` and actuals ``(time, series)`` of two series, A and B, with their hierarchy."""
    hierarchy = Hierarchy.from_frame(pd.DataFrame({"id": ["A", "B"]}), {"total": [], "id": ["id"]})
    a = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    b = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]])
    draws = np.stack([a, b], axis=-1).transpose(1, 0, 2)
    actual = np.array([[4.0, 0.0], [4.0, 3.0]])
    return draws, actual, hierarchy


class TestLevelScores:
    """Two series, A and B, three draws and two steps, scored at the total and per series.

    The quantiles over three draws ``a <= b <= c`` are ``(a + b) / 2`` at 0.25, ``b`` at 0.5 and ``c`` at 1.0. Per
    series, the 0.25 losses are A ``(0.25 * 2.5 + 0.25 * 1) / 2`` and B ``(0.75 * 0.5 + 0.25 * 2) / 2``, both
    0.4375; the 0.5 losses are A ``(0.5 * 2 + 0) / 2 = 0.5`` and B ``(0.5 * 1 + 0.5 * 2) / 2 = 0.75``; the 1.0
    losses are A ``(1 + 0) / 2`` and B ``(0 + 2) / 2``. The total's draws are ``[1, 3, 5]`` and ``[3, 5, 7]`` against
    4 and 7.
    """

    QUANTILES = [0.25, 0.5, 1.0]
    INTERVALS = [0.5, 1.0]
    # The naive scales are A 1.5 (from its first nonzero day), B 1.0 and the total 4 / 3.
    HISTORY = np.array([[0.0, 1.0], [2.0, 2.0], [4.0, 1.0], [3.0, 2.0]])
    WEIGHTS = np.array([3.0, 1.0])

    def test_pinball_matches_a_hand_computation(self, toy):
        scores = level_scores(*toy, self.QUANTILES, intervals=self.INTERVALS)
        assert scores["pinball"].dims == ("level", "quantile")
        assert list(scores["level"].values) == ["total", "id"]
        np.testing.assert_allclose(scores["quantile"], self.QUANTILES)
        np.testing.assert_allclose(scores["pinball"].sel(level="total"), [0.625, 0.75, 0.0])
        np.testing.assert_allclose(scores["pinball"].sel(level="id"), [0.4375, 0.625, 0.75])
        assert not scores.attrs["scaled"] and not scores.attrs["weighted"]

    def test_scaled_and_weighted_pinball_matches_a_hand_computation(self, toy):
        scores = level_scores(*toy, self.QUANTILES, history=self.HISTORY, weights=self.WEIGHTS)
        # The total is divided by 4 / 3; per series, A (weight 0.75) by 1.5 and B (weight 0.25) by 1.
        np.testing.assert_allclose(scores["pinball"].sel(level="total"), [0.46875, 0.5625, 0.0])
        expected = [0.75 * 0.4375 / 1.5 + 0.25 * 0.4375, 0.75 * 0.5 / 1.5 + 0.25 * 0.75, 0.75 * 0.5 / 1.5 + 0.25]
        np.testing.assert_allclose(scores["pinball"].sel(level="id"), expected)
        assert scores.attrs["scaled"] and scores.attrs["weighted"]

    def test_coverage_matches_a_hand_computation(self, toy):
        scores = level_scores(*toy, self.QUANTILES, intervals=self.INTERVALS)
        assert scores["coverage"].dims == ("level", "interval")
        np.testing.assert_allclose(scores["interval"], self.INTERVALS)
        # The 50% interval is [Q(0.25), Q(0.75)], its ends included: the total covers 4 in [2, 4] but not 7 in [4, 6].
        np.testing.assert_allclose(scores["coverage"].sel(level="total"), [0.5, 1.0])
        # Per series, [min, max] covers A's second step and B's first; the 50% interval only A's second.
        np.testing.assert_allclose(scores["coverage"].sel(level="id"), [0.25, 0.5])

    def test_default_quantiles_and_intervals_are_m5s(self, toy):
        scores = level_scores(*toy)
        np.testing.assert_allclose(scores["quantile"], [0.005, 0.025, 0.165, 0.25, 0.5, 0.75, 0.835, 0.975, 0.995])
        np.testing.assert_allclose(scores["interval"], [0.5, 0.67, 0.95, 0.99])
        assert scores["pinball"].to_pandas().shape == (2, 9)

    def test_data_array_and_dataset_inputs_score_as_the_array(self, toy):
        draws, actual, hierarchy = toy
        expected = level_scores(draws, actual, hierarchy, self.QUANTILES, intervals=self.INTERVALS)
        da = xr.DataArray(draws, dims=("sample", "time", "series"))
        truth = xr.DataArray(actual, dims=("time", "series"))
        for given, observed in [
            (da.transpose("series", "time", "sample"), truth.transpose("series", "time")),
            (xr.Dataset({"forecast_samples": da}), actual),
            (draws, truth.transpose("series", "time")),
        ]:
            xr.testing.assert_allclose(
                level_scores(given, observed, hierarchy, self.QUANTILES, intervals=self.INTERVALS), expected
            )

    def test_bad_inputs(self, toy):
        draws, actual, hierarchy = toy
        with pytest.raises(ValueError, match="without the sample axis"):
            level_scores(draws, actual[:1], hierarchy)
        with pytest.raises(ValueError, match="2 series"):
            level_scores(draws[..., :1], actual[..., :1], hierarchy)
        with pytest.raises(ValueError, match="quantiles must be"):
            level_scores(draws, actual, hierarchy, [0.5, 1.5])
        with pytest.raises(ValueError, match="weights must be"):
            level_scores(draws, actual, hierarchy, weights=np.array([1.0, -1.0]))
        with pytest.raises(ValueError, match="never changes"):
            level_scores(draws, actual, hierarchy, history=np.ones((4, 2)))
        with pytest.raises(ValueError, match="history must have shape"):
            level_scores(draws, actual, hierarchy, history=np.ones((4, 3)))
        with pytest.raises(ValueError, match="the actuals must have the draws' dims"):
            level_scores(xr.DataArray(draws, dims=("sample", "time", "series")), xr.DataArray(actual), hierarchy)


def _correlated_panel(rng: np.random.Generator, shape: tuple[int, ...], rho: float) -> np.ndarray:
    """Standard normal values of shape ``(..., series)`` whose series have correlation ``rho`` within a row."""
    common = rng.normal(size=(*shape[:-1], 1))
    return np.sqrt(rho) * common + np.sqrt(1.0 - rho) * rng.normal(size=shape)


class TestReorderDraws:
    """The Schaake shuffle: each series' draws keep their values and take the template's ranks across the samples."""

    N_SAMPLE, N_TIME, N_SERIES, RHO = 4000, 3, 10, 0.6

    @pytest.fixture
    def panel(self) -> tuple[np.ndarray, np.ndarray]:
        """Independent standard normal draws, and a template of past windows whose series have correlation 0.6."""
        rng = np.random.default_rng(3)
        shape = (self.N_SAMPLE, self.N_TIME, self.N_SERIES)
        return rng.normal(size=shape), _correlated_panel(rng, shape, self.RHO)

    def test_each_series_keeps_its_draws(self, panel):
        draws, template = panel
        out = reorder_draws(draws, template)
        assert out.shape == draws.shape
        np.testing.assert_array_equal(np.sort(out, axis=0), np.sort(draws, axis=0))

    def test_draws_take_the_ranks_of_the_template(self, panel):
        draws, template = panel
        out = reorder_draws(draws, template)
        ranks = np.argsort(np.argsort(out, axis=0), axis=0)
        np.testing.assert_array_equal(ranks, np.argsort(np.argsort(template, axis=0), axis=0))

    def test_the_total_spreads_as_the_template_does(self, panel):
        draws, template = panel
        # The total of n unit-variance series with correlation rho has sd sqrt(n + n (n - 1) rho): 8 here, against
        # sqrt(10) for independent draws.
        expected = np.sqrt(self.N_SERIES + self.N_SERIES * (self.N_SERIES - 1) * self.RHO)
        before = draws.sum(axis=-1).std(axis=0)
        after = reorder_draws(draws, template).sum(axis=-1).std(axis=0)
        np.testing.assert_allclose(before, np.sqrt(self.N_SERIES), rtol=0.05)
        np.testing.assert_allclose(after, template.sum(axis=-1).std(axis=0), rtol=0.05)
        np.testing.assert_allclose(after, expected, rtol=0.05)

    def test_level_scores_change_only_at_the_aggregate_levels(self):
        rng = np.random.default_rng(4)
        n_sample, n_time, n_series = 1000, 60, 8
        meta = pd.DataFrame({"store_id": np.arange(n_series) % 2, "item_id": np.arange(n_series)})
        hierarchy = Hierarchy.from_frame(meta, {"total": [], "store": ["store_id"], "item": ["item_id"]})
        draws = rng.normal(size=(n_sample, n_time, n_series))
        template = _correlated_panel(rng, draws.shape, self.RHO)
        actual = _correlated_panel(rng, (n_time, n_series), self.RHO)

        before = level_scores(draws, actual, hierarchy)
        after = level_scores(reorder_draws(draws, template), actual, hierarchy)
        xr.testing.assert_allclose(before.sel(level="item"), after.sel(level="item"))
        for name in ["total", "store"]:
            assert not np.allclose(before["pinball"].sel(level=name), after["pinball"].sel(level=name))
        # Independent draws make the total's 95% interval far too narrow for correlated actuals; reordered, it covers.
        assert before["coverage"].sel(level="total", interval=0.95) < 0.75
        assert after["coverage"].sel(level="total", interval=0.95) >= 0.85

    def test_ties_in_the_template_are_broken_at_random_by_the_seed(self):
        draws = np.arange(200.0).reshape(100, 1, 2)
        template = np.zeros_like(draws)
        first = reorder_draws(draws, template, seed=1)
        np.testing.assert_array_equal(first, reorder_draws(draws, template, seed=1))
        assert not np.array_equal(first, reorder_draws(draws, template, seed=2))
        # Tied windows put the two series in independent orders, not the same one.
        assert abs(np.corrcoef(first[:, 0, 0], first[:, 0, 1])[0, 1]) < 0.3

    def test_data_array_and_dataset_inputs_reorder_as_the_array(self, panel):
        draws, template = panel
        draws, template = draws[:50], template[:50]
        expected = reorder_draws(draws, template, seed=5)
        dims = ("sample", "time", "series")
        coords = {"sample": np.arange(50), "series": list("abcdefghij"), "fit_seed": ("sample", np.repeat([0, 1], 25))}
        da = xr.DataArray(draws, dims=dims, coords=coords, name="forecast_samples")
        given = da.transpose("series", "sample", "time")

        out = reorder_draws(given, xr.DataArray(template, dims=dims).transpose("time", "series", "sample"), seed=5)
        assert out.dims == given.dims and "fit_seed" not in out.coords
        assert list(out["series"].values) == list("abcdefghij")
        np.testing.assert_array_equal(out.transpose(*dims).values, expected)
        np.testing.assert_array_equal(reorder_draws(given, template, seed=5).transpose(*dims).values, expected)

        ds = xr.Dataset({"forecast_samples": da, "other": ("time", np.arange(3.0))})
        out = reorder_draws(ds, template, seed=5)
        assert isinstance(out, xr.Dataset) and "fit_seed" not in out.coords and "other" in out
        np.testing.assert_array_equal(out["forecast_samples"].values, expected)

    def test_bad_inputs(self, panel):
        draws, template = panel
        with pytest.raises(ValueError, match="the template must have the draws' shape"):
            reorder_draws(draws, template[:-1])
        with pytest.raises(ValueError, match="the template must be finite"):
            reorder_draws(draws[:2], np.full(draws[:2].shape, np.nan))
        with pytest.raises(ValueError, match="the template must have the draws' dims"):
            reorder_draws(xr.DataArray(draws, dims=("sample", "time", "series")), xr.DataArray(template))
        with pytest.raises(ValueError, match="no 'sample' dim"):
            reorder_draws(xr.DataArray(draws, dims=("draw", "time", "series")), template)
        with pytest.raises(KeyError, match="forecast_samples"):
            reorder_draws(xr.Dataset(), template)


def _ssp_panel(meta: pd.DataFrame, n_steps: int, horizon: int) -> tuple[np.ndarray, np.ndarray, xr.Dataset]:
    """A small level-plus-spend panel with one series per row of ``meta``, and a linear-filter prior for it."""
    n_series = len(meta)
    rng = np.random.default_rng(1)
    spend = rng.uniform(0.5, 1.5, size=(n_steps + horizon, n_series, 1))
    Z = np.concatenate([np.ones((n_steps + horizon, n_series, 1)), spend], axis=-1)
    y = Z @ np.array([1.0, 0.4]) + rng.normal(scale=0.1, size=(n_steps + horizon, n_series))
    prior = xr.Dataset(
        {
            "a0": (("state",), np.array([1.0, 0.3])),
            "P0": (("state",), np.array([0.5, 0.05])),
            "positivity": (("state",), np.array([False, True])),
            "sigma_q_alpha_prior": (("state",), np.full(2, 2.0)),
            "sigma_q_beta_prior": (("state",), np.full(2, 10.0)),
            "sigma_q_scale_prior": (("state",), np.full(2, 0.05)),
        },
        coords={"state": ["level", "spend"], "series": np.arange(n_series)},
    ).assign_attrs(sigma_q_family="beta")
    return y, Z, prior


def test_ssp_predict_goes_through_without_reshaping(meta, hierarchy):
    n_steps, horizon = 30, 4
    y, Z, prior = _ssp_panel(meta, n_steps, horizon)
    mcmc_args = {"num_warmup": 20, "num_samples": 20, "num_chains": 1, "progress_bar": False}
    forecast = SSP(prior, filter=Linear()).fit(y[:n_steps], Z[:n_steps], mcmc_args=mcmc_args).predict(Z[n_steps:])

    out = aggregate_draws(forecast, hierarchy)
    draws = forecast["forecast_samples"].values
    for name, sums in out.items():
        assert sums.dims == ("sample", "time", "group")
        np.testing.assert_allclose(sums.values, aggregate_draws(draws, hierarchy, level=name))
    np.testing.assert_allclose(out["total"].values[..., 0], draws.sum(axis=-1))

    q = draw_quantiles(out["store"], QUANTILES)
    assert q.dims == ("quantile", "time", "group")
    np.testing.assert_allclose(q.values, np.quantile(out["store"].values, QUANTILES, axis=0))
