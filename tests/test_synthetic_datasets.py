"""Tests of :mod:`bunobee.datasets.synthetic`, the known-truth panels of the example notebooks.

The same seed must give the same panel and another seed another one. ``SSP`` and ``HierarchicalCount`` must fit each
panel with their default settings and forecast its horizon. Short fits with the matching components must recover the
truth the panel reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from bunobee.datasets import CountPanel, SspPanel, make_count_panel, make_ssp_panel
from bunobee.models.count import HierarchicalCount, Level, Regressor, Seasonal
from bunobee.models.inference import SVI
from bunobee.models.ssp import SSP
from bunobee.models.ssp.transforms import validate_prior


def _assert_same(a, b) -> None:
    """Every field of two panels is equal."""
    for name in a.__dataclass_fields__:
        left, right = getattr(a, name), getattr(b, name)
        if isinstance(left, (pd.DataFrame, pd.Series)):
            pd.testing.assert_frame_equal(left, right)
        elif isinstance(left, xr.Dataset):
            xr.testing.assert_identical(left, right)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])
        else:
            np.testing.assert_array_equal(left, right)


# ---------------------------------------------------------------------------------------------------------------------
# SSP panel
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ssp_panel() -> SspPanel:
    return make_ssp_panel(seed=0)


@pytest.fixture(scope="module")
def ssp_fit(ssp_panel) -> SSP:
    return SSP(ssp_panel.prior).fit(ssp_panel.y, ssp_panel.Z)


class TestSspPanel:
    def test_same_seed_same_panel(self, ssp_panel):
        _assert_same(ssp_panel, make_ssp_panel(seed=0))

    def test_another_seed_another_panel(self, ssp_panel):
        assert not np.array_equal(ssp_panel.y, make_ssp_panel(seed=1).y)

    def test_layout(self, ssp_panel):
        p = ssp_panel
        assert (p.n_steps, p.horizon) == (80, 12)
        assert p.y.shape == (80, 3) and p.Z.shape == (80, 3, 2)
        assert p.y_future.shape == (12, 3) and p.Z_future.shape == (12, 3, 2)
        assert p.states.shape == (92, 2) and p.sigma_h.shape == (3,) and p.sigma_q.shape == (2,)
        assert p.state_names == ("level", "spend")
        assert list(p.prior["state"].values) == ["level", "spend"]
        np.testing.assert_array_equal(p.Z[..., 0], 1.0)
        validate_prior(p.prior, require_init=True, require_sigma_q=True)

    def test_y_is_the_design_times_the_states_plus_noise(self, ssp_panel):
        p = ssp_panel
        Z = np.concatenate([p.Z, p.Z_future])
        y = np.concatenate([p.y, p.y_future])
        residual = y - np.einsum("tjs,ts->tj", Z, p.states)
        np.testing.assert_allclose(residual.std(axis=0), p.sigma_h, rtol=0.25)

    def test_drifts_follow_their_settings(self):
        p = make_ssp_panel(regressors=("tv", "search"), coefs=[0.4, 0.8], coef_drift=[0.0, 0.01], level_drift=0.0)
        assert p.state_names == ("level", "tv", "search")
        np.testing.assert_array_equal(p.states[:, 0], 1.0)
        np.testing.assert_array_equal(p.states[:, 1], 0.4)
        assert (p.states[:, 2] > 0).all() and np.ptp(p.states[:, 2]) > 0
        np.testing.assert_array_equal(p.sigma_q, [0.0, 0.0, 0.01])

    def test_no_regressors_is_a_level_only_panel(self):
        p = make_ssp_panel(regressors=(), horizon=0)
        assert p.Z.shape == (80, 3, 1) and p.Z_future.shape == (0, 3, 1)
        assert p.state_names == ("level",)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"n_steps": 1}, "n_steps"),
            ({"horizon": -1}, "horizon"),
            ({"regressors": ("level",)}, "distinct"),
            ({"coefs": [0.5, 0.5]}, "coefs"),
            ({"coefs": -0.5}, "positive"),
            ({"coef_drift": -0.1}, "non-negative"),
            ({"noise": [0.1, 0.1]}, "noise"),
            ({"noise": 0.0}, "noise"),
        ],
    )
    def test_rejects_bad_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            make_ssp_panel(**kwargs)

    def test_ssp_fits_with_default_settings(self, ssp_fit, ssp_panel):
        forecast = ssp_fit.predict(ssp_panel.Z_future)
        assert forecast["forecast_samples"].shape == (500, ssp_panel.horizon, 3)
        assert np.isfinite(forecast["forecast_samples"].values).all()

    def test_ssp_recovers_the_truth(self, ssp_fit, ssp_panel):
        p = ssp_panel
        states = ssp_fit.idata_["at_nat"].mean(("chain", "draw")).values
        # The filtered states settle once the first steps are in.
        np.testing.assert_allclose(states[20:], p.states[20 : p.n_steps], atol=0.15)
        assert np.abs(states[20:] - p.states[20 : p.n_steps]).mean() < 0.06
        np.testing.assert_allclose(ssp_fit.idata_["sigma_h"].mean(("chain", "draw")).values, p.sigma_h, atol=0.03)


# ---------------------------------------------------------------------------------------------------------------------
# Count panel
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def count_panel() -> CountPanel:
    return make_count_panel(seed=0)


class TestCountPanel:
    def test_same_seed_same_panel(self, count_panel):
        _assert_same(count_panel, make_count_panel(seed=0))

    def test_another_seed_another_panel(self, count_panel):
        assert not count_panel.y.equals(make_count_panel(seed=1).y)

    def test_layout(self, count_panel):
        p = count_panel
        assert p.y.shape == (168, 20) and p.y_future.shape == (28, 20)
        assert list(p.y.columns) == list(p.meta["series_id"]) == list(p.y_future.columns)
        assert p.y.index[0] == pd.Timestamp("2024-01-01") and p.y_future.index[0] == p.y.index[-1] + pd.Timedelta("1D")
        assert (p.y.to_numpy() >= 0).all() and np.issubdtype(p.y.to_numpy().dtype, np.integer)
        assert p.covariates["weekday"].shape == (168,) and p.covariates["promo"].shape == (168, 20)
        assert p.covariates_future["weekday"].shape == (28,) and p.covariates_future["promo"].shape == (28, 20)
        np.testing.assert_array_equal(p.covariates["weekday"], p.y.index.dayofweek)
        assert p.level.shape == (20,) and p.weekday.shape == (2, 7) and p.promo.shape == (2,)
        assert p.mean.shape == (196, 20)
        np.testing.assert_allclose(p.weekday.sum(axis=1), 0.0, atol=1e-12)
        hierarchy = p.hierarchy
        assert hierarchy.names == ["total", "store", "dept", "group"]
        assert [hierarchy[name].n_groups for name in hierarchy.names] == [1, 2, 2, 4]

    def test_mean_follows_the_truth(self, count_panel):
        p = count_panel
        store = p.hierarchy["store"].group_idx
        dept = p.hierarchy["dept"].group_idx
        weekday = np.concatenate([p.covariates["weekday"], p.covariates_future["weekday"]])
        promo = np.concatenate([p.covariates["promo"], p.covariates_future["promo"]])
        expected = np.exp(p.level + p.weekday[dept][:, weekday].T + p.promo[store] * promo)
        np.testing.assert_allclose(p.mean, expected)
        counts = np.concatenate([p.y.to_numpy(), p.y_future.to_numpy()])
        np.testing.assert_allclose(counts.mean(), p.mean.mean(), rtol=0.05)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"n_stores": 0}, "n_stores"),
            ({"per_group": 1.5}, "per_group"),
            ({"horizon": -1}, "horizon"),
            ({"level_range": (0.0, 5.0)}, "level_range"),
            ({"promo_rate": 1.5}, "promo_rate"),
            ({"concentration": 0.0}, "concentration"),
        ],
    )
    def test_rejects_bad_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            make_count_panel(**kwargs)

    def test_hierarchical_count_fits_with_default_settings(self, count_panel):
        model = HierarchicalCount().fit(count_panel.y)
        forecast = model.predict(horizon=count_panel.y_future.shape[0])
        assert forecast["forecast_samples"].shape == (500, 28, 20)
        assert list(forecast["series"].values) == list(count_panel.meta["series_id"])

    def test_hierarchical_count_recovers_the_truth(self, count_panel):
        p = count_panel
        model = HierarchicalCount(
            level=Level(walk=None),
            components=[Seasonal(7, pool_by="dept", index="weekday"), Regressor("promo", pool_by="store")],
            hierarchy=p.hierarchy,
            inference=SVI(steps=1500, num_draws=200),
        ).fit(p.y, p.covariates)
        posterior_mean = model.idata_.mean(("chain", "draw"))
        np.testing.assert_allclose(posterior_mean["seasonal/group"].values, p.weekday, atol=0.1)
        np.testing.assert_allclose(posterior_mean["promo/coef"].values, p.promo, atol=0.1)
        level = model._fitted["offset"] + posterior_mean["level/intercept"].values
        assert np.abs(level - p.level).mean() < 0.08
        forecast = model.predict(p.covariates_future)
        assert forecast["forecast_samples"].shape == (200, 28, 20)
