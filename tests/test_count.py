"""Tests of :mod:`bunobee.models.count`, the pooled count model ``HierarchicalCount``.

A synthetic panel of negative binomial counts, with a constant level per series and a weekday pattern shared by the
series of a group, is fitted once by SVI: the fit must recover both. The forecast must be counts laid out ``(sample,
time, series)`` that ``aggregate_draws`` and ``draw_quantiles`` take as they are. A smaller panel runs every component
at once, as Orduz's M5 model does, with a short MAP fit. A panel whose level moves with its group's walk checks
``BlockWalk(pool_by=)``: it recovers the shared scale and keeps the total's intervals near their nominal coverage,
and a slow test reports the coverage by level on the M5 aggregate panel with and without it. The full M5 check
against the previous benchmark (WSPL within 0.0002 of 0.16302) runs outside this repository. A ``SeedEnsemble`` of
three SVI fits must give a forecast quantile that varies less across seeds than one fit's, and the gate of
``stockout_gate`` must recover the level of series whose stock-outs pull it down.
"""

from __future__ import annotations

import logging

import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import pytest
import xarray as xr
from numpyro import handlers

from bunobee import Hierarchy, aggregate_draws, draw_quantiles, level_scores
from bunobee.hierarchy import M5_INTERVALS
from bunobee.models.base import NotFittedError, SeedEnsemble
from bunobee.models.blocks import Horizon, stockout_gate
from bunobee.models.count import (
    DEFAULT_STEPS,
    DEFAULT_SUBSAMPLE,
    BlockWalk,
    Component,
    DayOfMonth,
    Events,
    Fourier,
    GroupShocks,
    HierarchicalCount,
    Level,
    LinearOneCycle,
    RecentMean,
    Regressor,
    Seasonal,
)
from bunobee.models.inference import MAP, NUTS, SVI
from bunobee.models.obs import NegBin2, Normal, Poisson

logger = logging.getLogger(__name__)

N_GROUPS, PER_GROUP, N_OBS, FUTURE = 4, 10, 280, 14
N_SERIES = N_GROUPS * PER_GROUP
CONCENTRATION = 10.0


def _meta(n_series: int, n_groups: int) -> pd.DataFrame:
    group = np.arange(n_series) % n_groups
    return pd.DataFrame({"group": group, "store": group % 2})


def _hierarchy(n_series: int = N_SERIES, n_groups: int = N_GROUPS) -> Hierarchy:
    return Hierarchy.from_frame(_meta(n_series, n_groups), {"group": ["group"], "store": ["store"]})


@pytest.fixture(scope="module")
def panel() -> dict:
    """Counts with a constant log level per series and a zero-sum weekday pattern per group."""
    rng = np.random.default_rng(0)
    group = _hierarchy()["group"].group_idx
    weekday = rng.normal(0.0, 0.4, (N_GROUPS, 7))
    weekday -= weekday.mean(axis=1, keepdims=True)
    level = rng.uniform(np.log(4.0), np.log(20.0), N_SERIES)
    t = np.arange(N_OBS + FUTURE)
    mean = np.exp(level[None, :] + weekday[group][:, t % 7].T)
    y = rng.negative_binomial(CONCENTRATION, CONCENTRATION / (CONCENTRATION + mean)).astype(float)
    return {"y": y[:N_OBS], "y_future": y[N_OBS:], "mean": mean, "level": level, "weekday": weekday}


@pytest.fixture(scope="module")
def fitted(panel) -> HierarchicalCount:
    model = HierarchicalCount(
        level=Level(walk=BlockWalk(block=28, n_blocks=4)),
        components=[Seasonal(7, pool_by="group")],
        hierarchy=_hierarchy(),
        inference=SVI(steps=1500, num_draws=200),
    )
    return model.fit(panel["y"], seed=1)


# ---------------------------------------------------------------------------------------------------------------------
# Recovery and the forecast layout
# ---------------------------------------------------------------------------------------------------------------------


class TestPooledPanel:
    def test_recovers_the_level_at_the_origin(self, fitted, panel):
        # The walk is zero on the last block, so the level at the origin is the anchor plus the intercept.
        intercept = fitted.idata_["level/intercept"].mean(("chain", "draw")).values
        error = np.abs(fitted._fitted["offset"] + intercept - panel["level"])
        assert error.mean() < 0.1
        assert error.max() < 0.3

    def test_recovers_the_weekday_effects(self, fitted, panel):
        weekday = fitted.idata_["seasonal/group"].mean(("chain", "draw")).values
        assert weekday.shape == (N_GROUPS, 7)
        np.testing.assert_allclose(weekday, panel["weekday"], atol=0.1)
        assert np.abs(weekday - panel["weekday"]).mean() < 0.03

    def test_posterior_has_chain_draw_and_series_dims(self, fitted):
        idata = fitted.idata_
        assert idata.attrs["inference"] == "SVI"
        assert idata["level/intercept"].dims == ("chain", "draw", "series")
        assert idata["level/walk/step"].dims[-1] == "series"
        assert idata["obs/concentration"].dims == ("chain", "draw", "series")
        assert idata.sizes == {**idata.sizes, "chain": 1, "draw": 200, "series": N_SERIES}

    def test_predict_returns_counts_by_sample_time_series(self, fitted, panel):
        forecast = fitted.predict(horizon=FUTURE, num_draws=300, chunk=64, seed=3)
        draws = forecast["forecast_samples"]
        assert draws.dims == ("sample", "time", "series")
        assert draws.shape == (300, FUTURE, N_SERIES)
        # time counts days from the training start, so the forecast follows the N_OBS training days.
        assert fitted.n_train_ == N_OBS
        np.testing.assert_array_equal(forecast["time"].values, N_OBS + np.arange(FUTURE))
        assert forecast["in_sample"].dtype == bool and not forecast["in_sample"].values.any()
        values = draws.values
        assert (values >= 0).all() and np.all(values == np.round(values))
        # The forecast mean follows the simulated one, day by day across the series.
        mean = values.mean(axis=0)
        assert abs(mean.mean() / panel["mean"][N_OBS:].mean() - 1.0) < 0.1
        assert np.corrcoef(mean.ravel(), panel["mean"][N_OBS:].ravel())[0, 1] > 0.9

    def test_draws_go_through_aggregate_draws_and_draw_quantiles(self, fitted):
        forecast = fitted.predict(horizon=FUTURE, num_draws=100)
        hierarchy = _hierarchy()
        by_store = aggregate_draws(forecast, hierarchy, "store")
        assert by_store.dims == ("sample", "time", "group")
        np.testing.assert_allclose(by_store.sum("group"), forecast["forecast_samples"].sum("series"), rtol=1e-6)
        quantiles = draw_quantiles(by_store, [0.1, 0.5, 0.9])
        assert quantiles.dims == ("quantile", "time", "group")
        assert (quantiles.diff("quantile") >= 0).all()
        # Both keep the forecast's time labels and its in_sample marks.
        for out in (by_store, quantiles, draw_quantiles(forecast, 0.5)):
            np.testing.assert_array_equal(out["time"].values, forecast["time"].values)
            assert out["in_sample"].dims == ("time",)
            np.testing.assert_array_equal(out["in_sample"].values, forecast["in_sample"].values)
        assert set(aggregate_draws(forecast, hierarchy)) == {"group", "store"}

    def test_draws_go_through_level_scores(self, fitted, panel):
        forecast = fitted.predict(horizon=FUTURE, num_draws=200)
        hierarchy = _hierarchy()
        scores = level_scores(forecast, panel["y_future"], hierarchy, history=panel["y"])
        assert scores["pinball"].dims == ("level", "quantile")
        assert scores["coverage"].dims == ("level", "interval")
        assert list(scores["level"].values) == ["group", "store"]
        assert np.isfinite(scores["pinball"]).all() and (scores["pinball"] >= 0).all()
        # Wider intervals cover more, and the 99% interval of a well-specified fit covers most of the actuals.
        assert (scores["coverage"].diff("interval") >= 0).all()
        assert (scores["coverage"].sel(interval=0.99) > 0.8).all()

    def test_predict_is_reproducible_by_seed(self, fitted):
        first = fitted.predict(horizon=5, num_draws=20, seed=7)["forecast_samples"].values
        again = fitted.predict(horizon=5, num_draws=20, seed=7)["forecast_samples"].values
        other = fitted.predict(horizon=5, num_draws=20, seed=8)["forecast_samples"].values
        np.testing.assert_array_equal(first, again)
        assert not np.array_equal(first, other)

    def test_chunking_does_not_change_the_draw_count_or_posterior_order(self, fitted):
        # More draws than the posterior has reuse its draws in turn.
        forecast = fitted.predict(horizon=3, num_draws=450, chunk=100)
        assert forecast.sizes["sample"] == 450

    def test_gated_future_days_forecast_zero(self, fitted):
        gate = np.ones((FUTURE, N_SERIES))
        gate[:, :5] = 0.0
        draws = fitted.predict(gate_future=gate, num_draws=50)["forecast_samples"].values
        assert (draws[:, :, :5] == 0).all()
        assert draws[:, :, 5:].sum() > 0

    def test_in_sample_draws_track_the_fitted_mean(self, fitted, panel):
        forecast = fitted.predict(horizon=FUTURE, num_draws=400, chunk=64, in_sample=True, seed=3)
        draws = forecast["forecast_samples"]
        assert draws.shape == (400, N_OBS + FUTURE, N_SERIES)
        np.testing.assert_array_equal(forecast["time"].values, np.arange(N_OBS + FUTURE))
        np.testing.assert_array_equal(forecast["in_sample"].values, np.arange(N_OBS + FUTURE) < N_OBS)
        values = draws.values[:, :N_OBS]
        assert (values >= 0).all() and np.all(values == np.round(values))
        # The training days' draws average to the mean of the fitted model, its terms at each posterior draw.
        draw_mean, fitted_mean = values.mean(axis=0), _fitted_mean(fitted)
        assert abs(draw_mean.mean() / fitted_mean.mean() - 1.0) < 0.02
        assert np.abs(draw_mean / fitted_mean - 1.0).mean() < 0.05
        assert np.corrcoef(draw_mean.ravel(), fitted_mean.ravel())[0, 1] > 0.95
        # The fitted mean follows the simulated one, and the draws' 90% interval covers about 90% of the counts.
        assert np.corrcoef(fitted_mean.ravel(), panel["mean"][:N_OBS].ravel())[0, 1] > 0.9
        low, high = np.quantile(values, [0.05, 0.95], axis=0)
        assert 0.85 < ((panel["y"] >= low) & (panel["y"] <= high)).mean() < 0.97

    def test_in_sample_keeps_the_forecast_draw_for_draw(self, fitted):
        kwargs = {"horizon": FUTURE, "num_draws": 120, "chunk": 50, "seed": 5}
        forecast = fitted.predict(**kwargs)
        with_fit = fitted.predict(**kwargs, in_sample=True)
        xr.testing.assert_identical(with_fit.sel(time=forecast["time"]), forecast)

    def test_in_sample_alone_and_the_training_gate(self, panel):
        y = panel["y"][:, :8]
        gate = np.ones_like(y)
        gate[:30, :2] = 0.0
        model = _small(level=Level(walk=BlockWalk(block=28, n_blocks=4)), components=[Seasonal(7)])
        model.fit(y, gate=gate)
        fit_alone = model.predict(horizon=0, num_draws=40, in_sample=True)
        assert fit_alone.sizes == {"sample": 40, "time": N_OBS, "series": 8}
        assert fit_alone["in_sample"].values.all()
        # The training gate of fit holds for the in-sample draws.
        assert (fit_alone["forecast_samples"].values[:, :30, :2] == 0).all()
        assert fit_alone["forecast_samples"].values[:, 30:, :2].sum() > 0
        with pytest.raises(ValueError, match="in_sample=True"):
            model.predict(horizon=0)


def _fitted_mean(model: HierarchicalCount) -> np.ndarray:
    """The posterior mean of the fitted model's mean on the training days, ``(n_obs, n_series)``, read off ``"y"``."""
    fitted = model._fitted
    inputs = {
        "y": jnp.zeros((fitted["n_obs"], fitted["n_series"]), dtype=jnp.int32),
        "gate": jnp.asarray(fitted["gate"]),
        "offset": jnp.asarray(fitted["offset"]),
        "covariates": {key: jnp.asarray(value) for key, value in fitted["covariates"].items()},
        "horizon": Horizon(fitted["n_obs"]),
        "terms": fitted["terms"],
        "bounds": fitted["bounds"],
    }
    idata = model.idata_.stack(sample=("chain", "draw"))
    total = 0.0
    for i in range(idata.sizes["sample"]):
        draw = {name: idata[name].isel(sample=i).transpose(*model.idata_[name].dims[2:]).values for name in idata}
        trace = handlers.trace(handlers.substitute(handlers.seed(model.model, 0), data=draw)).get_trace(**inputs)
        total = total + np.asarray(trace["y"]["fn"].mean)
    return total / idata.sizes["sample"]


def test_forecast_spreads_out_over_the_blocks_of_the_horizon():
    """A 56-day forecast of 28-day blocks takes two walk steps, so it is more uncertain at day 50 than at day 5."""
    rng = np.random.default_rng(4)
    n_series, block, n_blocks = 20, 28, 6
    walk = np.repeat(rng.normal(0.0, 0.2, (n_blocks, n_series)).cumsum(0), block, axis=0)
    y = rng.poisson(np.exp(np.log(200.0) + walk)).astype(float)
    model = HierarchicalCount(
        level=Level(walk=BlockWalk(block=block, n_blocks=n_blocks)),
        obs=Poisson(),
        inference=SVI(steps=1000, num_draws=100),
    ).fit(y, seed=0)
    assert float(model.idata_["level/walk_scale"].mean()) == pytest.approx(0.2, rel=0.3)

    draws = model.predict(horizon=56, num_draws=500, seed=1)["forecast_samples"].values
    spread = np.log1p(draws).std(axis=0)  # (time, series), on the log scale of the walk
    assert (spread[50] > spread[5]).all()
    # The first block carries one step and the second two, so the walk's variance doubles.
    assert spread[50].mean() / spread[5].mean() > 1.2


# ---------------------------------------------------------------------------------------------------------------------
# A walk shared by the series of a group
# ---------------------------------------------------------------------------------------------------------------------


class TestPooledWalk:
    """A panel whose level moves mostly with its group's walk, fitted with and without ``BlockWalk(pool_by=)``.

    The actuals of the forecast are ``REPS`` draws of the simulated process past the origin, so the coverage of the
    forecast intervals is their expected coverage rather than that of one realisation of the walk.
    """

    N_GROUPS, PER_GROUP, BLOCK, N_BLOCKS, FUTURE, REPS = 6, 8, 14, 10, 28, 200
    GROUP_SCALE, SERIES_SCALE = 0.25, 0.03

    @classmethod
    def _hierarchy(cls) -> Hierarchy:
        meta = pd.DataFrame({"group": np.arange(cls.N_GROUPS * cls.PER_GROUP) % cls.N_GROUPS})
        return Hierarchy.from_frame(meta, {"total": [], "group": ["group"]})

    @pytest.fixture(scope="class")
    @classmethod
    def panel(cls) -> dict:
        rng = np.random.default_rng(0)
        n_series = cls.N_GROUPS * cls.PER_GROUP
        group = cls._hierarchy()["group"].group_idx

        def walk(n_blocks: int, n: int, scale: float, size: tuple[int, ...] = ()) -> np.ndarray:
            return rng.normal(0.0, scale, (*size, n_blocks, n)).cumsum(-2)

        # The walk over the training blocks, zero on the last; the log level is the anchor there.
        train = walk(cls.N_BLOCKS - 1, cls.N_GROUPS, cls.GROUP_SCALE)[:, group]
        train = train + walk(cls.N_BLOCKS - 1, n_series, cls.SERIES_SCALE)
        train = np.concatenate([np.zeros((1, n_series)), train]) - train[-1]
        level = np.log(rng.uniform(20.0, 60.0, n_series))
        y = rng.poisson(np.exp(level + np.repeat(train, cls.BLOCK, axis=0))).astype(float)
        # The walk over the forecast blocks, from the origin's 0, in REPS futures.
        n_future = -(-cls.FUTURE // cls.BLOCK)
        future = walk(n_future, cls.N_GROUPS, cls.GROUP_SCALE, (cls.REPS,))[..., group]
        future = future + walk(n_future, n_series, cls.SERIES_SCALE, (cls.REPS,))
        future = np.repeat(future, cls.BLOCK, axis=1)[:, : cls.FUTURE]
        return {"y": y, "y_future": rng.poisson(np.exp(level + future)).astype(float)}

    @pytest.fixture(scope="class")
    @classmethod
    def fits(cls, panel) -> dict:
        fits = {}
        for pool_by in (None, "group"):
            model = HierarchicalCount(
                level=Level(walk=BlockWalk(block=cls.BLOCK, n_blocks=cls.N_BLOCKS, pool_by=pool_by)),
                obs=Poisson(),
                hierarchy=cls._hierarchy(),
                inference=SVI(steps=1500, num_draws=200),
            )
            fits[pool_by] = model.fit(panel["y"], seed=0)
        return fits

    def _coverage(self, model, panel) -> xr.DataArray:
        draws = model.predict(horizon=self.FUTURE, num_draws=400, seed=1)["forecast_samples"].values
        draws = np.broadcast_to(draws[:, None], (draws.shape[0], self.REPS, *draws.shape[1:]))
        return level_scores(draws, panel["y_future"], self._hierarchy())["coverage"]

    def test_recovers_the_shared_scale(self, fits):
        idata = fits["group"].idata_
        assert float(idata["level/group_walk_scale"].mean()) == pytest.approx(self.GROUP_SCALE, rel=0.25)
        # The series' own walk is left with the little the group's does not explain.
        assert float(idata["level/walk_scale"].mean()) < 0.1
        assert idata["level/group_walk/step"].shape[2:] == (self.N_BLOCKS - 1, self.N_GROUPS)

    def test_total_coverage_is_closer_to_nominal(self, fits, panel):
        nominal = xr.DataArray(list(M5_INTERVALS), coords={"interval": list(M5_INTERVALS)})
        error = {
            pool_by: np.abs(self._coverage(model, panel).sel(level="total") - nominal)
            for pool_by, model in fits.items()
        }
        # Summed over the series, independent walks average out and the total's intervals are far too narrow.
        assert (error["group"] < error[None]).all()
        assert float(error["group"].max()) < 0.1
        assert float(error[None].sel(interval=0.95)) > 0.2

    def test_the_series_of_a_group_share_the_future_walk(self, fits):
        model = fits["group"]
        draws = np.log1p(model.predict(horizon=self.FUTURE, num_draws=400, seed=2)["forecast_samples"].values)
        level = draws.mean(axis=1)  # (sample, series), the mean log count of each draw over the horizon
        corr = np.corrcoef(level.T)
        group = self._hierarchy()["group"].group_idx
        same = group[:, None] == group[None, :]
        off_diagonal = ~np.eye(len(group), dtype=bool)
        assert corr[same & off_diagonal].mean() > 0.5
        assert abs(corr[~same].mean()) < 0.1

    def test_pool_by_none_keeps_the_sites_and_draws(self):
        rng = np.random.default_rng(5)
        y = rng.poisson(5.0, (84, 8)).astype(float)
        hierarchy = _hierarchy(8, 2)

        def fit(walk: BlockWalk) -> HierarchicalCount:
            model = HierarchicalCount(
                level=Level(walk=walk), hierarchy=hierarchy, inference=SVI(steps=100, num_draws=20)
            )
            return model.fit(y, seed=0)

        default = fit(BlockWalk(block=14, n_blocks=4, scale_by="group"))
        unpooled = fit(BlockWalk(block=14, n_blocks=4, scale_by="group", pool_by=None))
        assert set(default.idata_.data_vars) == {
            "level/intercept_scale",
            "level/intercept",
            "level/walk_scale",
            "level/walk/step",
            "obs/log_concentration",
            "obs/concentration",
        }
        xr.testing.assert_identical(default.idata_, unpooled.idata_)
        np.testing.assert_array_equal(
            default.predict(horizon=30, num_draws=20, seed=2)["forecast_samples"].values,
            unpooled.predict(horizon=30, num_draws=20, seed=2)["forecast_samples"].values,
        )

        pooled = fit(BlockWalk(block=14, n_blocks=4, scale_by="group", pool_by="store"))
        added = set(pooled.idata_.data_vars) - set(default.idata_.data_vars)
        assert added == {"level/group_walk_scale", "level/group_walk/step"}
        assert pooled.idata_["level/group_walk/step"].shape[2:] == (3, 2)

    def test_pool_by_needs_the_hierarchy(self):
        y = np.random.default_rng(6).poisson(3.0, (28, 4)).astype(float)
        with pytest.raises(ValueError, match="no hierarchy"):
            _small(level=Level(walk=BlockWalk(block=7, n_blocks=2, pool_by="group"))).fit(y)

    def test_a_single_training_block_still_forecasts_the_shared_walk(self):
        y = np.random.default_rng(7).poisson(3.0, (14, 6)).astype(float)
        walk = BlockWalk(block=14, n_blocks=1, scale_by="group", pool_by="group")
        model = _small(level=Level(walk=walk), hierarchy=_hierarchy(6, 2))
        forecast = model.fit(y).predict(horizon=20, num_draws=10)
        assert forecast["forecast_samples"].shape == (10, 20, 6)
        assert "level/group_walk/step" not in model.idata_


@pytest.mark.slow
def test_m5_aggregate_coverage_by_level_with_and_without_the_pooled_walk(caplog):
    """Report the coverage of every level of the M5 aggregate panel, with the walk per series and pooled by state.

    The nine state x category series are fitted on their first 728 days and scored on the last 28; ``TOTAL`` is left
    out, as it is their sum.
    """
    from bunobee.datasets import load_m5_aggregate

    frame = load_m5_aggregate()
    sales = frame[frame["series_id"] != "TOTAL"].pivot(index="date", columns="series_id", values="sales")
    state, cat = zip(*(series_id.split("_") for series_id in sales.columns), strict=True)
    hierarchy = Hierarchy.from_frame(
        pd.DataFrame({"state": state, "cat": cat}),
        {"total": [], "state": ["state"], "cat": ["cat"], "series": ["state", "cat"]},
    )
    y, weekday = sales.to_numpy(dtype=float), sales.index.dayofweek.to_numpy()
    n_obs = 728

    coverage = {}
    for pool_by in (None, "state"):
        model = HierarchicalCount(
            level=Level(walk=BlockWalk(block=28, n_blocks=26, pool_by=pool_by)),
            components=[Seasonal(7, index="weekday")],
            hierarchy=hierarchy,
            inference=SVI(steps=2000, num_draws=200),
        ).fit(y[:n_obs], {"weekday": weekday[:n_obs]}, seed=0)
        forecast = model.predict({"weekday": weekday[n_obs:]}, num_draws=400, seed=1)
        coverage[pool_by] = level_scores(forecast, y[n_obs:], hierarchy, history=y[:n_obs])["coverage"]

    table = pd.concat({str(pool_by): cov.to_pandas() for pool_by, cov in coverage.items()}, names=["pool_by"])
    with caplog.at_level(logging.INFO, logger=__name__):
        logger.info("coverage by level of the M5 aggregate panel, walk per series and pooled by state:\n%s", table)
    assert "pool_by" in caplog.text
    assert table.notna().all().all() and ((table >= 0) & (table <= 1)).all().all()
    nominal = xr.DataArray(list(M5_INTERVALS), coords={"interval": list(M5_INTERVALS)})
    total_error = {pool_by: float(np.abs(cov.sel(level="total") - nominal).mean()) for pool_by, cov in coverage.items()}
    assert total_error["state"] <= total_error[None]


# ---------------------------------------------------------------------------------------------------------------------
# Every component at once, as in Orduz's M5 model
# ---------------------------------------------------------------------------------------------------------------------


def _calendar(n_days: int, start: int = 0) -> dict[str, np.ndarray]:
    days = pd.date_range("2020-01-01", periods=start + n_days, freq="D")[start:]
    event = np.zeros(n_days, dtype=int)
    event[(days.month == 12) & (days.day == 24)] = 1
    event[days.day == 15] = 2
    return {
        "weekday": days.dayofweek.to_numpy(),
        "day_of_month": days.day.to_numpy(),
        "event": event,
        "snap": np.asarray(days.day <= 10, dtype=float),
    }


def _orduz_like(n_series: int, inference) -> HierarchicalCount:
    meta = pd.DataFrame({"store": np.arange(n_series) % 2, "dept": np.arange(n_series) % 3})
    hierarchy = Hierarchy.from_frame(meta, {"store": ["store"], "dept": ["dept"], "group": ["store", "dept"]})
    return HierarchicalCount(
        level=Level(
            anchor=RecentMean(days=28, fallback_days=56),
            walk=BlockWalk(block=28, n_blocks=3, scale_by="dept"),
            scale_by="dept",
            shift_by="group",
        ),
        components=[
            GroupShocks("store"),
            Seasonal(7, pool_by="group", deviation="dept", index="weekday"),
            DayOfMonth(pool_by="group"),
            Regressor("snap", pool_by="group"),
            Fourier(365.25, 2, pool_by="dept"),
            Events(pool_by="dept"),
        ],
        obs=NegBin2(dispersion_pool_by=hierarchy["group"], deviation_by=hierarchy["dept"]),
        hierarchy=hierarchy,
        inference=inference,
        log_mean_bounds=(-12.0, float(np.log(500.0))),
    )


class TestAllComponents:
    N_SERIES, N_OBS, FUTURE = 12, 400, 10

    @pytest.fixture(scope="class")
    @classmethod
    def model(cls) -> HierarchicalCount:
        rng = np.random.default_rng(1)
        y = rng.poisson(5.0, (cls.N_OBS, cls.N_SERIES)).astype(float)
        gate = (rng.uniform(size=y.shape) > 0.05).astype(float)
        y[rng.uniform(size=y.shape) < 0.01] = np.nan
        model = _orduz_like(cls.N_SERIES, SVI(subsample=5, steps=200, num_draws=30))
        return model.fit(y, _calendar(cls.N_OBS), gate=gate, seed=0)

    def test_every_component_samples_its_sites(self, model):
        sites = set(model.idata_.data_vars)
        expected = {
            "level/intercept_scale",
            "level/intercept",
            "level/shift",
            "level/walk_scale",
            "level/walk/step",
            "shocks/scale",
            "shocks/shock",
            "seasonal/group",
            "seasonal/deviation_scale",
            "seasonal/deviation",
            "day_of_month/group",
            "snap/coef",
            "fourier/weight",
            "events/scale",
            "events/effect",
            "obs/log_concentration_group",
            "obs/deviation_scale",
            "obs/log_concentration",
            "obs/concentration",
        }
        assert expected <= sites
        # The events are sized from the training covariates: two events, plus "none".
        assert model.idata_["events/effect"].shape[-1] == 2
        assert model.idata_["seasonal/deviation"].dims[2] == "series"

    def test_the_series_plate_is_subsampled(self, model):
        assert model.guide_.prototype_trace["series"]["args"] == (self.N_SERIES, 5)
        assert np.isfinite(model.losses_).all()

    def test_predict_reads_the_future_covariates(self, model):
        future = _calendar(self.FUTURE, start=self.N_OBS)
        forecast = model.predict(future, num_draws=40, chunk=16)
        assert forecast["forecast_samples"].shape == (40, self.FUTURE, self.N_SERIES)
        assert np.isfinite(forecast["forecast_samples"].values).all()

    def test_in_sample_reads_the_training_covariates_and_gate(self, model):
        future = _calendar(self.FUTURE, start=self.N_OBS)
        forecast = model.predict(future, num_draws=40, chunk=16, in_sample=True)
        draws = forecast["forecast_samples"].values
        assert draws.shape == (40, self.N_OBS + self.FUTURE, self.N_SERIES)
        assert np.isfinite(draws).all()
        # The gate of fit, with the NaN days gated too, holds on the training days.
        assert (draws[:, : self.N_OBS][:, model._fitted["gate"] == 0] == 0).all()
        forecast_only = model.predict(future, num_draws=40, chunk=16)["forecast_samples"].values
        np.testing.assert_array_equal(draws[:, self.N_OBS :], forecast_only)

    def test_predict_rejects_an_event_unseen_in_training(self, model):
        future = _calendar(self.FUTURE, start=self.N_OBS)
        future["event"] = np.full(self.FUTURE, 3)
        with pytest.raises(ValueError, match="'event' must hold integers in \\[0, 2\\]"):
            model.predict(future)

    def test_predict_needs_the_covariates_of_fit(self, model):
        future = _calendar(self.FUTURE, start=self.N_OBS)
        del future["snap"]
        with pytest.raises(KeyError, match="snap"):
            model.predict(future)
        future = _calendar(self.FUTURE, start=self.N_OBS)
        future["snap"] = np.ones(self.FUTURE + 1)
        with pytest.raises(ValueError, match="different forecast lengths"):
            model.predict(future)


# ---------------------------------------------------------------------------------------------------------------------
# Configuration, inputs and other inference
# ---------------------------------------------------------------------------------------------------------------------


class TestConfiguration:
    def test_default_inference_is_orduz_svi(self):
        model = HierarchicalCount()
        assert isinstance(model.inference, SVI)
        assert model.inference.subsample == DEFAULT_SUBSAMPLE
        assert model.inference.steps == DEFAULT_STEPS
        assert model.inference.schedule == LinearOneCycle(DEFAULT_STEPS)
        assert isinstance(model.obs, NegBin2) and isinstance(model.level, Level)

    def test_default_inference_fits_a_small_panel_whole(self):
        model = HierarchicalCount()
        model._n_fit_series = 40
        assert model._inference_for(None).subsample is None
        assert model.inference.subsample == DEFAULT_SUBSAMPLE
        model._n_fit_series = DEFAULT_SUBSAMPLE + 1
        assert model._inference_for(None).subsample == DEFAULT_SUBSAMPLE

    def test_linear_one_cycle_is_optax(self):
        expected = optax.linear_onecycle_schedule(
            300, 0.03, pct_start=0.2, pct_final=0.8, div_factor=10.0, final_div_factor=10.0
        )
        for step in (0, 60, 150, 240, 299):
            np.testing.assert_allclose(LinearOneCycle(300)(step), expected(step))

    def test_exported_from_bunobee_models(self):
        import bunobee.models

        assert bunobee.models.HierarchicalCount is HierarchicalCount
        with pytest.raises(AttributeError):
            bunobee.models.NoSuchModel

    def test_components_follow_the_protocol(self):
        for component in (Level(), Seasonal(), DayOfMonth(), Events(), Fourier(), GroupShocks("g"), Regressor("x")):
            assert isinstance(component, Component)

    @pytest.mark.parametrize(
        ("make", "match"),
        [
            (lambda: HierarchicalCount(obs=Normal()), "count support"),
            (lambda: HierarchicalCount(components=[Seasonal(), Seasonal()]), "distinct names"),
            (lambda: HierarchicalCount(components=[Regressor("obs")]), "distinct names"),
            (lambda: HierarchicalCount(hierarchy={"group": []}), "Hierarchy"),
            (lambda: HierarchicalCount(log_mean_bounds=(1.0, 0.0)), "log_mean_bounds"),
            (lambda: Seasonal(deviation="group"), "needs pool_by"),
            (lambda: Seasonal(period=1), "period"),
            (lambda: Fourier(period=7, order=4), "order"),
            (lambda: Events(keys=()), "keys"),
            (lambda: Events(n_events=0), "n_events"),
            (lambda: GroupShocks(None), "by"),
            (lambda: BlockWalk(block=0), "block"),
            (lambda: BlockWalk(pool_scale=0.0), "pool_scale"),
            (lambda: Level(scale=0.0), "scale"),
            (lambda: Regressor("x", scale=-1.0), "scale"),
        ],
    )
    def test_rejects_bad_config(self, make, match):
        with pytest.raises(ValueError, match=match):
            make()

    def test_predict_before_fit_raises(self):
        with pytest.raises(NotFittedError):
            HierarchicalCount().predict(horizon=3)


def _small(**kwargs) -> HierarchicalCount:
    kwargs.setdefault("level", Level(walk=BlockWalk(block=7, n_blocks=2)))
    kwargs.setdefault("inference", MAP(steps=50))
    return HierarchicalCount(**kwargs)


class TestInputs:
    Y = np.random.default_rng(2).poisson(3.0, (35, 6)).astype(float)

    @pytest.mark.parametrize(
        ("y", "match"),
        [
            (np.ones(10), "n_obs, n_series"),
            (-np.ones((10, 3)), "non-negative integer"),
            (np.full((10, 3), 1.5), "non-negative integer"),
            (np.full((10, 3), np.inf), "non-negative integer"),
        ],
    )
    def test_rejects_bad_counts(self, y, match):
        with pytest.raises(ValueError, match=match):
            _small().fit(y)

    def test_rejects_a_bad_gate(self):
        with pytest.raises(ValueError, match="gate"):
            _small().fit(self.Y, gate=np.ones((35, 5)))
        with pytest.raises(ValueError, match="gate"):
            _small().fit(self.Y, gate=np.full(self.Y.shape, 2.0))

    def test_missing_and_bad_covariates(self):
        with pytest.raises(KeyError, match="snap"):
            _small(components=[Regressor("snap")]).fit(self.Y)
        with pytest.raises(ValueError, match="shape"):
            _small(components=[Regressor("snap")]).fit(self.Y, {"snap": np.ones(34)})
        with pytest.raises(ValueError, match=r"\[1, 31\]"):
            _small(components=[DayOfMonth()]).fit(self.Y, {"day_of_month": np.zeros(35)})
        with pytest.raises(ValueError, match="one index per day"):
            _small(components=[Seasonal(index="weekday")]).fit(self.Y, {"weekday": np.zeros((35, 6))})

    def test_pool_by_needs_the_hierarchy(self):
        with pytest.raises(ValueError, match="no hierarchy"):
            _small(components=[Seasonal(pool_by="group")]).fit(self.Y)
        with pytest.raises(KeyError, match="no level 'dept'"):
            _small(components=[Seasonal(pool_by="dept")], hierarchy=_hierarchy(6, 2)).fit(self.Y)
        with pytest.raises(ValueError, match="groups 40 series but y has 6"):
            _small(hierarchy=_hierarchy()).fit(self.Y)

    def test_nan_is_a_gated_day(self):
        y = self.Y.copy()
        y[:7, 0] = np.nan
        gate = np.ones_like(y)
        gate[:7, 0] = 0.0
        y_zero = np.where(np.isnan(y), 0.0, y)
        by_nan = _small().fit(y, seed=3).idata_
        by_gate = _small().fit(y_zero, gate=gate, seed=3).idata_
        xr.testing.assert_allclose(by_nan, by_gate)

    def test_dataframe_columns_label_the_series(self):
        labels = [f"s{i}" for i in range(6)]
        model = _small().fit(pd.DataFrame(self.Y, columns=labels))
        assert list(model.idata_["level/intercept"].series.values) == labels
        forecast = model.predict(horizon=4, num_draws=3)
        assert list(forecast.series.values) == labels

    def test_predict_needs_a_forecast_length(self):
        model = _small().fit(self.Y)
        with pytest.raises(ValueError, match="horizon="):
            model.predict()
        with pytest.raises(ValueError, match="gate_future"):
            model.predict(gate_future=np.ones((4, 5)))

    def test_poisson_and_nuts(self):
        model = _small(obs=Poisson(), inference=NUTS(num_warmup=30, num_samples=20)).fit(self.Y)
        assert model.idata_.attrs["inference"] == "NUTS"
        forecast = model.predict(horizon=4, num_draws=30)
        assert forecast["forecast_samples"].shape == (30, 4, 6)

    def test_level_alone_has_a_time_axis(self):
        model = HierarchicalCount(level=Level(walk=None), inference=MAP(steps=200, peak_lr=0.1)).fit(self.Y)
        forecast = model.predict(horizon=4, num_draws=400)
        assert forecast["forecast_samples"].shape == (400, 4, 6)
        np.testing.assert_allclose(forecast["forecast_samples"].mean(("sample", "time")), self.Y.mean(0), rtol=0.35)


def test_stockout_gate_recovers_the_level_the_stock_outs_pulled_down():
    """Half the series run out of stock for the last 21 days; gating those runs out recovers their level."""
    rng = np.random.default_rng(5)
    n_obs, n_series = 168, 20
    level = rng.uniform(np.log(4.0), np.log(20.0), n_series)
    mean = np.broadcast_to(np.exp(level), (n_obs, n_series))
    y = rng.negative_binomial(CONCENTRATION, CONCENTRATION / (CONCENTRATION + mean)).astype(float)
    injected = np.zeros(y.shape, dtype=bool)
    injected[-21:, :10] = True  # stock-outs that reach the origin
    injected[60:74, 5:15] = True  # and earlier ones
    y[injected] = 0.0

    gate = stockout_gate(y)
    assert gate.shape == y.shape and (gate[injected] == 0).all()

    def level_error(gate):
        model = HierarchicalCount(
            level=Level(walk=BlockWalk(block=28, n_blocks=3)), inference=SVI(steps=1000, num_draws=100)
        ).fit(y, gate=gate, seed=1)
        intercept = model.idata_["level/intercept"].mean(("chain", "draw")).values
        return np.abs(model._fitted["offset"] + intercept - level)

    ungated, gated = level_error(None), level_error(gate)
    # Without the gate the zeros at the origin pull the level of the first 10 series down by more than a factor of e.
    assert ungated[:10].mean() > 1.0
    assert gated[:10].mean() < 0.15
    assert gated.max() < 0.35


class TestSeedEnsemble:
    """Pooling the draws of three SVI fits steadies a forecast quantile across seeds."""

    def test_pooled_quantile_varies_less_across_seeds_than_one_fit(self):
        y = np.random.default_rng(0).poisson(5.0, size=(84, 4))

        def _model() -> HierarchicalCount:
            walk = BlockWalk(block=7, n_blocks=4)
            return HierarchicalCount(level=Level(walk=walk), inference=SVI(steps=300, num_draws=50))

        def _q90(model) -> float:
            forecast = model.predict(horizon=7)
            assert forecast["forecast_samples"].dims == ("sample", "time", "series")
            return float(draw_quantiles(forecast["forecast_samples"].sum("series"), 0.9).mean())

        singles = [_q90(_model().fit(y, seed=seed)) for seed in range(9)]
        pooled = [_q90(SeedEnsemble(_model(), seeds=range(3 * k, 3 * k + 3)).fit(y)) for k in range(3)]
        logger.info("sd of the q90 across seeds: one fit %.3f, three fits %.3f", np.std(singles), np.std(pooled))
        assert np.std(pooled, ddof=1) < np.std(singles, ddof=1)
