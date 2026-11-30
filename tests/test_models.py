"""Tests of the model classes: the ``Forecaster`` contract, ``DLT``, ``SSP`` and ``SeedEnsemble``.

The classes are shells over functions that have their own tests, so the main checks here are equivalences: ``DLT``
must reproduce ``run_dlt_model`` / ``make_inference`` exactly, and ``SSP`` must reproduce the NUTS model the
``ssp_05`` / ``ssp_06`` prototypes write by hand. The fits are tiny on purpose: the point is the wiring. The
inference methods themselves are tested in ``test_inference.py``.
"""

from __future__ import annotations

import copy
import functools

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pandas as pd
import pytest
import xarray as xr
from numpyro import distributions as dist
from numpyro.infer import MCMC, NUTS

from bunobee.models.base import Forecaster, NotFittedError, SeedEnsemble
from bunobee.models.inference import MAP, SVI
from bunobee.models.inference import NUTS as NUTSInference
from bunobee.models.dlt import DLT, make_inference, run_dlt_model
from bunobee.models.obs import NegBin2, Normal, Poisson, StudentT
from bunobee.models.ssp import EKF, SSP, Filter, Linear, StateSpace, transform_to_ekf_st
from bunobee.models.ssp.forecast import POSITIVITY_FLOOR
from bunobee.models.ssp.kalman_1d_st import kalman_filter_1d_st, kalman_rts_smoother_1d_st
from bunobee.models.ssp.kalman_1d_st_ekf import kalman_filter_1d_ekf_st
from bunobee.regression import RegressionScheme

MCMC_ARGS = {"num_warmup": 40, "num_samples": 40, "num_chains": 1, "progress_bar": False}
N_STEPS, N_SERIES, HORIZON = 40, 2, 5
STATES = ["level", "spend_1", "spend_2"]
SERIES = ["north", "south"]
EXPONENT = 1.0


# ---------------------------------------------------------------------------
# Data and priors
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def panel() -> tuple[np.ndarray, np.ndarray]:
    """A small ``(y, Z)`` panel: a level plus two positive spend effects shared by two series."""
    rng = np.random.default_rng(0)
    spend = rng.uniform(0.5, 1.5, size=(N_STEPS + HORIZON, N_SERIES, 2))
    Z = np.concatenate([np.ones((N_STEPS + HORIZON, N_SERIES, 1)), spend], axis=-1)
    y = Z @ np.array([1.0, 0.4, 0.2]) + rng.normal(scale=0.1, size=(N_STEPS + HORIZON, N_SERIES))
    return y, Z


def _prior(family: str = "beta", compressed: bool = True, anchors: bool = True) -> xr.Dataset:
    """Natural-scale prior over ``STATES``: a free level and two positivity spend states."""
    n_states = len(STATES)
    data = {
        "a0": (("state",), np.array([1.0, 0.3, 0.3])),
        "P0": (("state",), np.array([0.5, 0.05, 0.05])),
        "positivity": (("state",), np.array([False, True, True])),
    }
    sigma_dims, k = (("sigma_q",), 2) if compressed else (("state",), n_states)
    if family == "beta":
        data["sigma_q_alpha_prior"] = (sigma_dims, np.full(k, 2.0))
        data["sigma_q_beta_prior"] = (sigma_dims, np.full(k, 10.0))
        data["sigma_q_scale_prior"] = (sigma_dims, np.full(k, 0.05))
    else:
        data["sigma_q_loc_prior"] = (sigma_dims, np.full(k, 0.01))
        data["sigma_q_scale_prior"] = (sigma_dims, np.full(k, 0.01))
    coords = {"state": STATES, "series": SERIES}
    if compressed:
        coords["sigma_q"] = ["level", "spend"]
    if anchors:
        data["a_obs"] = (("time", "state"), np.zeros((N_STEPS, n_states)))
        data["P_obs"] = (("time", "state"), np.full((N_STEPS, n_states), np.inf))
        coords["time"] = pd.date_range("2026-01-01", periods=N_STEPS)
    return xr.Dataset(data, coords=coords).assign_attrs(sigma_q_family=family)


@pytest.fixture(scope="module")
def ekf_fit(panel) -> SSP:
    y, Z = panel
    return SSP(_prior(), filter=EKF(exponent=EXPONENT)).fit(y[:N_STEPS], Z[:N_STEPS], mcmc_args=MCMC_ARGS)


@pytest.fixture(scope="module")
def linear_fit(panel) -> SSP:
    y, Z = panel
    return SSP(_prior(), filter=Linear()).fit(y[:N_STEPS], Z[:N_STEPS], mcmc_args=MCMC_ARGS)


# ---------------------------------------------------------------------------
# Forecaster
# ---------------------------------------------------------------------------


class TestForecaster:
    def test_is_abstract(self):
        with pytest.raises(TypeError):
            Forecaster()

    @pytest.mark.parametrize("make", [lambda: DLT(0.5, 0.5, 0.8), lambda: SSP(_prior())])
    def test_posterior_before_fit_raises(self, make):
        model = make()
        assert not model.is_fitted
        with pytest.raises(NotFittedError, match="fit"):
            model.idata_
        with pytest.raises(NotFittedError, match="fit"):
            model.mcmc_

    def test_failed_refit_keeps_the_previous_fit(self, panel, monkeypatch):
        y, Z = panel
        model = SSP(_prior(), filter=EKF(exponent=EXPONENT)).fit(y[:N_STEPS], Z[:N_STEPS], mcmc_args=MCMC_ARGS)
        before = model.idata_

        def _broken(*args, **kwargs):
            raise RuntimeError("packaging failed")

        monkeypatch.setattr(model, "_to_idata", _broken)
        with pytest.raises(RuntimeError, match="packaging failed"):
            model.fit(y[:N_STEPS], Z[:N_STEPS], mcmc_args=MCMC_ARGS, seed=1)
        assert model.idata_ is before


# ---------------------------------------------------------------------------
# DLT
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dlt_y() -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.linspace(10.0, 15.0, 20) + rng.normal(scale=0.3, size=20)


@pytest.fixture(scope="module")
def dlt_regression(dlt_y):
    rng = np.random.default_rng(3)
    cov = pd.DataFrame(np.abs(rng.normal(size=(20, 2))), columns=["s1", "ctrl"])
    scheme = RegressionScheme()
    scheme.add_regressors(["s1", "ctrl"], coef_sign=["+", "="], loc_prior=0.0, scale_prior=1.0)
    return dlt_y + 0.5 * cov["s1"].to_numpy(), cov, scheme


class TestDLT:
    def test_fit_matches_run_dlt_model(self, dlt_y):
        model = DLT(0.5, 0.5, 0.8).fit(dlt_y, mcmc_args=MCMC_ARGS, seed=3)
        expected = run_dlt_model(jax.random.PRNGKey(3), 0.5, 0.5, 0.8, dlt_y, mcmc_run_args=MCMC_ARGS)
        xr.testing.assert_identical(model.idata_, expected.assign_attrs(inference="NUTS"))

    def test_nuts_inference_matches_mcmc_args(self, dlt_y):
        by_args = DLT(0.5, 0.5, 0.8).fit(dlt_y, mcmc_args=MCMC_ARGS, seed=3)
        by_inference = DLT(0.5, 0.5, 0.8, inference=NUTSInference(**MCMC_ARGS)).fit(dlt_y, seed=3)
        xr.testing.assert_identical(by_inference.idata_, by_args.idata_)

    @pytest.mark.parametrize("inference", [MAP(steps=200), SVI(steps=200, num_draws=20)], ids=["map", "svi"])
    def test_svi_and_map_fit_and_predict(self, dlt_y, inference):
        model = DLT(0.5, 0.5, 0.8, inference=inference).fit(dlt_y)
        assert model.idata_["yhat"].dims == ("chain", "draw", "time")
        assert model.idata_.sizes["chain"] == 1
        assert model.idata_.attrs["inference"] == inference.name
        forecast = model.predict(horizon=5)
        assert forecast["forecast_samples"].shape == (inference.num_draws, 5, 1)

    def test_fit_with_regression_matches_run_dlt_model(self, dlt_regression):
        y, cov, scheme = dlt_regression
        model = DLT(0.5, 0.5, 0.8, regression_scheme=scheme, noise_dist="student_t")
        model.fit(y, cov, mcmc_args=MCMC_ARGS)
        expected = run_dlt_model(
            jax.random.PRNGKey(0),
            0.5,
            0.5,
            0.8,
            y,
            mcmc_run_args=MCMC_ARGS,
            regression_scheme=scheme,
            covariates_df=cov,
            noise_dist="student_t",
        )
        xr.testing.assert_identical(model.idata_, expected.assign_attrs(inference="NUTS"))

    def test_predict_is_the_horizon_of_make_inference(self, dlt_y):
        model = DLT(0.5, 0.5, 0.8).fit(dlt_y, mcmc_args=MCMC_ARGS)
        n_train = len(dlt_y)
        forecast = model.predict(horizon=5, noise_embed=True, seed=7)
        expected = make_inference(
            jax.random.PRNGKey(7), model.idata_, 0.5, 0.5, 0.8, end_step=n_train + 5, noise_embed=True
        )
        assert forecast["forecast_samples"].shape == (MCMC_ARGS["num_samples"], 5, 1)
        np.testing.assert_array_equal(forecast.time, n_train + np.arange(5))
        assert not forecast["in_sample"].values.any()
        np.testing.assert_array_equal(forecast.series, [0])
        for name, source in [
            ("forecast_samples", "forecast_samples"),
            ("eps_samples", "eps_samples"),
            ("mu_samples", "dlt_comp_samples"),
        ]:
            np.testing.assert_array_equal(forecast[name].values[..., 0], expected[source].values[:, n_train:])

    def test_predict_with_regression_is_the_horizon_of_make_inference(self, dlt_regression):
        y, cov, scheme = dlt_regression
        model = DLT(0.5, 0.5, 0.8, regression_scheme=scheme).fit(y, cov, mcmc_args=MCMC_ARGS)
        covariates_future = cov.iloc[:4]
        forecast = model.predict(covariates_future=covariates_future, transform_callback=np.exp, seed=3)
        # make_inference takes the training covariates followed by the future ones
        future = pd.concat([cov, covariates_future], ignore_index=True)
        expected = make_inference(
            jax.random.PRNGKey(3), model.idata_, 0.5, 0.5, 0.8, covariates_df=future, transform_callback=np.exp
        )
        np.testing.assert_array_equal(forecast.time, len(y) + np.arange(4))
        assert set(forecast.data_vars) == {"forecast_samples", "mu_samples"}
        np.testing.assert_array_equal(
            forecast["forecast_samples"].values[..., 0], expected["forecast_samples"].values[:, len(y) :]
        )
        # mu is the untransformed trend plus regression, so the transform maps it onto forecast_samples
        mu = expected["dlt_comp_samples"].values + expected["reg_comp_samples"].values.sum(axis=-1)
        np.testing.assert_array_equal(forecast["mu_samples"].values[..., 0], mu[:, len(y) :])
        np.testing.assert_allclose(np.exp(forecast["mu_samples"]), forecast["forecast_samples"])

    def test_predict_in_sample_covers_every_step(self, dlt_y):
        model = DLT(0.5, 0.5, 0.8, inference=MAP(steps=50)).fit(dlt_y)
        forecast = model.predict(horizon=3, in_sample=True, seed=1)
        expected = make_inference(jax.random.PRNGKey(1), model.idata_, 0.5, 0.5, 0.8, end_step=len(dlt_y) + 3)
        assert forecast["forecast_samples"].dims == ("sample", "time", "series")
        np.testing.assert_array_equal(forecast["forecast_samples"].values[..., 0], expected["forecast_samples"].values)
        np.testing.assert_array_equal(forecast.time, np.arange(len(dlt_y) + 3))
        np.testing.assert_array_equal(forecast["in_sample"], np.arange(len(dlt_y) + 3) < len(dlt_y))
        in_sample_only = model.predict(horizon=0, in_sample=True)
        assert in_sample_only.sizes["time"] == len(dlt_y)
        assert in_sample_only["in_sample"].values.all()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({}, "horizon is required"),
            ({"horizon": 0}, "past the train end"),
            ({"horizon": -3}, "non-negative"),
            ({"horizon": 2, "conditional_response": np.zeros(22)}, r"shape \(2,\)"),
        ],
        ids=["missing", "zero", "negative", "conditional_response_over_every_step"],
    )
    def test_predict_needs_a_horizon(self, dlt_y, kwargs, match):
        model = DLT(0.5, 0.5, 0.8, inference=MAP(steps=50)).fit(dlt_y)
        with pytest.raises(ValueError, match=match):
            model.predict(**kwargs)

    def test_predict_with_regression_in_sample_matches_make_inference(self, dlt_regression):
        y, cov, scheme = dlt_regression
        model = DLT(0.5, 0.5, 0.8, regression_scheme=scheme, inference=MAP(steps=50)).fit(y, cov)
        # extra columns and another column order are fine: the regressors are picked by name
        covariates_future = cov.iloc[:3, ::-1].assign(unused=1.0)
        forecast = model.predict(covariates_future=covariates_future, noise_embed=True, in_sample=True, seed=2)
        future = pd.concat([cov, cov.iloc[:3]], ignore_index=True)
        expected = make_inference(
            jax.random.PRNGKey(2), model.idata_, 0.5, 0.5, 0.8, covariates_df=future, noise_embed=True
        )
        np.testing.assert_array_equal(forecast["forecast_samples"].values[..., 0], expected["forecast_samples"].values)
        np.testing.assert_array_equal(forecast.time, np.arange(len(y) + 3))
        np.testing.assert_array_equal(forecast["in_sample"], np.arange(len(y) + 3) < len(y))

    def test_predict_conditional_response_covers_the_forecast_steps(self, dlt_y):
        model = DLT(0.5, 0.5, 0.8, inference=MAP(steps=50)).fit(dlt_y)
        actuals = np.array([np.nan, dlt_y[-1] + 1.0, np.nan, np.nan])
        forecast = model.predict(horizon=4, conditional_response=actuals, seed=6)
        every_step = np.concatenate([np.full(len(dlt_y), np.nan), actuals])
        expected = make_inference(
            jax.random.PRNGKey(6), model.idata_, 0.5, 0.5, 0.8, end_step=len(dlt_y) + 4, conditional_response=every_step
        )
        np.testing.assert_array_equal(
            forecast["forecast_samples"].values[..., 0], expected["forecast_samples"].values[:, len(dlt_y) :]
        )
        assert not np.array_equal(forecast["mu_samples"].values, model.predict(horizon=4, seed=6)["mu_samples"].values)

    @pytest.mark.parametrize(
        ("make_kwargs", "match"),
        [
            (lambda cov: {"horizon": 3}, "covariates_future is required"),
            (lambda cov: {"horizon": 2, "covariates_future": cov.iloc[:3]}, "must be len"),
            (lambda cov: {"covariates_future": cov.iloc[:3, :1]}, "lacks the regressor columns"),
        ],
        ids=["missing", "horizon_mismatch", "missing_columns"],
    )
    def test_predict_checks_the_future_covariates(self, dlt_regression, make_kwargs, match):
        y, cov, scheme = dlt_regression
        model = DLT(0.5, 0.5, 0.8, regression_scheme=scheme, inference=MAP(steps=20)).fit(y, cov)
        with pytest.raises(ValueError, match=match):
            model.predict(**make_kwargs(cov))

    def test_predict_rejects_future_covariates_without_a_scheme(self, dlt_y, dlt_regression):
        _, cov, _ = dlt_regression
        model = DLT(0.5, 0.5, 0.8, inference=MAP(steps=20)).fit(dlt_y)
        with pytest.raises(ValueError, match="covariates_future was given"):
            model.predict(covariates_future=cov.iloc[:3])

    @pytest.mark.parametrize("noise_embed", [False, True], ids=["mu", "noise"])
    def test_predict_layout_matches_ssp(self, dlt_y, linear_fit, panel, noise_embed):
        _, Z = panel
        dlt = DLT(0.5, 0.5, 0.8, inference=MAP(steps=50)).fit(dlt_y)
        dlt_forecast = dlt.predict(horizon=HORIZON, noise_embed=noise_embed)
        ssp_forecast = linear_fit.predict(Z[N_STEPS:], noise_embed=noise_embed)
        assert list(dlt_forecast.data_vars) == list(ssp_forecast.data_vars)
        for name in ssp_forecast.data_vars:
            assert dlt_forecast[name].dims == ssp_forecast[name].dims
        assert dlt_forecast.sizes["time"] == ssp_forecast.sizes["time"] == HORIZON

    def test_regression_needs_covariates(self, dlt_regression):
        y, _, scheme = dlt_regression
        with pytest.raises(ValueError, match="covariates_df is required"):
            DLT(0.5, 0.5, 0.8, regression_scheme=scheme).fit(y)

    def test_covariates_need_a_regression_scheme(self, dlt_regression):
        y, cov, _ = dlt_regression
        with pytest.raises(ValueError, match="no regression_scheme"):
            DLT(0.5, 0.5, 0.8).fit(y, cov)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"noise_dist": "cauchy"}, "noise_dist"),
            ({"noise_dist": "student_t", "min_nu": 10.0, "max_nu": 5.0}, "min_nu"),
            ({"pos_coef_sum_scale": 0.0}, "positive"),
        ],
    )
    def test_rejects_bad_config_at_construction(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            DLT(0.5, 0.5, 0.8, **kwargs)

    @pytest.mark.parametrize(
        ("obs", "noise_dist_kwargs"),
        [
            (Normal(), {"noise_dist": "normal"}),
            (StudentT(), {"noise_dist": "student_t"}),
            (StudentT(min_nu=3.0, max_nu=30.0), {"noise_dist": "student_t", "min_nu": 3.0, "max_nu": 30.0}),
        ],
        ids=["normal", "student_t", "student_t_bounds"],
    )
    def test_obs_matches_noise_dist(self, dlt_regression, obs, noise_dist_kwargs):
        y, cov, scheme = dlt_regression
        by_obs = DLT(0.5, 0.5, 0.8, regression_scheme=scheme, obs=obs).fit(y, cov, mcmc_args=MCMC_ARGS, seed=2)
        by_name = DLT(0.5, 0.5, 0.8, regression_scheme=scheme, **noise_dist_kwargs)
        by_name.fit(y, cov, mcmc_args=MCMC_ARGS, seed=2)
        xr.testing.assert_identical(by_obs.idata_, by_name.idata_)
        xr.testing.assert_identical(
            by_obs.predict(covariates_future=cov.iloc[:5], noise_embed=True, seed=4),
            by_name.predict(covariates_future=cov.iloc[:5], noise_embed=True, seed=4),
        )

    def test_obs_sets_the_priors(self, dlt_y):
        model = DLT(0.5, 0.5, 0.8, obs=StudentT(min_nu=20.0, max_nu=21.0), inference=MAP(steps=50)).fit(dlt_y)
        assert 20.0 <= float(model.idata_["nu"].squeeze()) <= 21.0
        forecast = model.predict(horizon=3, noise_embed=True)
        assert np.isfinite(forecast["forecast_samples"]).all()

    @pytest.mark.parametrize("obs", [NegBin2(), Poisson()], ids=["negbin2", "poisson"])
    def test_rejects_a_count_family(self, obs):
        with pytest.raises(ValueError, match="real support"):
            DLT(0.5, 0.5, 0.8, obs=obs)

    def test_rejects_obs_with_noise_dist(self):
        with pytest.raises(ValueError, match="not both"):
            DLT(0.5, 0.5, 0.8, obs=StudentT(), noise_dist="student_t")

    def test_rejects_a_non_family(self):
        with pytest.raises(TypeError, match="observation family"):
            DLT(0.5, 0.5, 0.8, obs="normal")


# ---------------------------------------------------------------------------
# SSP
# ---------------------------------------------------------------------------


def _hand_written_idata(prior: xr.Dataset, y: np.ndarray, Z: np.ndarray, linear: bool = False) -> dict:
    """The ``ssp_05`` (linear) / ``ssp_06`` (EKF) NUTS model, written out by hand as the prototypes do."""
    full = prior.assign(P0=(("state", "state_dual"), np.diag(prior["P0"].values)))
    prior_ekf = full if linear else transform_to_ekf_st(full, EXPONENT)
    a0 = jnp.asarray(prior_ekf["a0"].values)
    P0 = jnp.asarray(prior_ekf["P0"].values)
    a_obs = jnp.asarray(prior_ekf["a_obs"].values)
    P_obs = jnp.asarray(prior_ekf["P_obs"].values)
    positivity = jnp.asarray(prior_ekf["positivity"].values).astype(bool)
    sdy = jnp.asarray(np.std(y, axis=0))
    alpha = jnp.asarray(prior_ekf["sigma_q_alpha_prior"].values)
    beta = jnp.asarray(prior_ekf["sigma_q_beta_prior"].values)
    scale = jnp.asarray(prior_ekf["sigma_q_scale_prior"].values)
    n_states = a0.shape[0]

    def nuts_fn():
        with numpyro.plate("series", y.shape[1]):
            sigma_h_raw = numpyro.sample("sigma_h_raw", dist.Beta(2.0, 10.0))
        sigma_h = numpyro.deterministic("sigma_h", sigma_h_raw * sdy)
        sigma_q_compressed = numpyro.sample("sigma_q_raw", dist.Beta(alpha, beta)) * scale
        sigma_q = numpyro.deterministic(
            "sigma_q", jnp.concatenate([sigma_q_compressed[:1], jnp.full(n_states - 1, sigma_q_compressed[1])])
        )
        kernel = kalman_filter_1d_st if linear else functools.partial(kalman_filter_1d_ekf_st, exponent=EXPONENT)
        lp, at, *_ = kernel(
            a0=a0,
            P0=P0,
            Z=jnp.asarray(Z),
            sigma_h=sigma_h,
            sigma_q=sigma_q,
            y=jnp.asarray(y),
            logp=True,
            positivity=positivity,
            a_obs=a_obs,
            P_obs=P_obs,
        )
        numpyro.factor("lp", lp)
        numpyro.deterministic("at", at)

    mcmc = MCMC(NUTS(nuts_fn), **MCMC_ARGS)
    mcmc.run(jax.random.PRNGKey(0))
    return mcmc.get_samples(group_by_chain=True)


class TestSSPFit:
    @pytest.mark.parametrize("fit_name", ["ekf_fit", "linear_fit"])
    def test_matches_the_hand_written_prototype_model(self, request, panel, fit_name):
        y, Z = panel
        fit = request.getfixturevalue(fit_name)
        expected = _hand_written_idata(_prior(), y[:N_STEPS], Z[:N_STEPS], linear=fit_name == "linear_fit")
        for name in ("sigma_h", "sigma_q", "at"):
            np.testing.assert_allclose(fit.idata_[name].values, np.asarray(expected[name]), rtol=1e-5)

    def test_posterior_layout(self, ekf_fit):
        idata = ekf_fit.idata_
        assert idata["at"].dims == ("chain", "draw", "time", "state")
        assert idata["at_nat"].dims == ("chain", "draw", "time", "state")
        assert idata["mu"].dims == ("chain", "draw", "time", "series")
        assert idata["sigma_h"].dims == ("chain", "draw", "series")
        assert idata["sigma_q_raw"].dims == ("chain", "draw", "sigma_q_group")
        assert list(idata["state"].values) == STATES
        assert list(idata["series"].values) == SERIES
        assert list(idata["sigma_q_group"].values) == ["level", "spend"]
        assert len(idata["time"]) == N_STEPS
        assert idata.attrs == {
            "exponent": EXPONENT,
            "link": "exp",
            "filter": "EKF",
            "inference": "NUTS",
        }
        np.testing.assert_array_equal(idata["positivity"].values, [False, True, True])

    def test_compressed_sigma_q_is_shared_by_the_later_states(self, ekf_fit):
        sigma_q = ekf_fit.idata_["sigma_q"].values
        np.testing.assert_array_equal(sigma_q[..., 1], sigma_q[..., 2])
        assert not np.allclose(sigma_q[..., 0], sigma_q[..., 1])

    def test_natural_states_are_exp_of_the_positivity_states(self, ekf_fit):
        idata = ekf_fit.idata_
        at, at_nat = idata["at"].values, idata["at_nat"].values
        np.testing.assert_allclose(at_nat[..., 0], at[..., 0])
        np.testing.assert_allclose(at_nat[..., 1:], np.exp(EXPONENT * at[..., 1:]), rtol=1e-6)

    def test_mu_is_the_design_times_the_natural_states(self, panel, ekf_fit):
        _, Z = panel
        idata = ekf_fit.idata_
        expected = np.einsum("tjs,cdts->cdtj", Z[:N_STEPS], idata["at_nat"].values)
        np.testing.assert_allclose(idata["mu"].values, expected, rtol=1e-6)

    def test_linear_filter_floors_the_positivity_states(self, linear_fit):
        idata = linear_fit.idata_
        assert idata.attrs["link"] == "identity"
        assert idata.attrs == {"link": "identity", "filter": "Linear", "inference": "NUTS"}
        assert "at_nat" not in idata
        assert (idata["at"].values[..., 1:] >= POSITIVITY_FLOOR).all()

    def test_truncated_normal_sigma_q_per_state(self, panel):
        y, Z = panel
        model = SSP(_prior("truncated_normal", compressed=False), filter=EKF(exponent=EXPONENT))
        idata = model.fit(y[:N_STEPS], Z[:N_STEPS], mcmc_args=MCMC_ARGS).idata_
        assert idata["sigma_q_raw"].dims == ("chain", "draw", "state")
        assert (idata["sigma_q"].values > 0).all()

    def test_missing_observations_are_predict_only_steps(self, panel):
        y, Z = panel
        y_gappy = y[:N_STEPS].copy()
        y_gappy[10:15, 0] = np.nan
        idata = SSP(_prior(), filter=EKF(exponent=EXPONENT)).fit(y_gappy, Z[:N_STEPS], mcmc_args=MCMC_ARGS).idata_
        assert np.isfinite(idata["at"].values).all()
        assert np.isfinite(idata["sigma_h"].values).all()

    def test_one_series(self, panel):
        y, Z = panel
        prior = _prior(anchors=False).drop_vars("series")
        model = SSP(prior, filter=EKF(exponent=EXPONENT)).fit(y[:N_STEPS, 0], Z[:N_STEPS, 0], mcmc_args=MCMC_ARGS)
        assert model.idata_.sizes["series"] == 1
        forecast = model.predict(Z[N_STEPS:, 0])
        assert forecast["forecast_samples"].shape == (MCMC_ARGS["num_samples"], HORIZON, 1)


class TestSSPPredict:
    @pytest.mark.parametrize("fit_name", ["ekf_fit", "linear_fit"])
    def test_matches_forecast_ssp_on_the_posterior(self, request, panel, fit_name):
        from bunobee.models.ssp import forecast_ssp

        model = request.getfixturevalue(fit_name)
        _, Z = panel
        forecast = model.predict(Z[N_STEPS:], noise_embed=True, seed=5)
        expected = forecast_ssp(model.idata_, Z[N_STEPS:], noise_embed=True, seed=5)
        xr.testing.assert_identical(forecast, model._with_time(expected))
        assert forecast["forecast_samples"].shape == (MCMC_ARGS["num_samples"], HORIZON, N_SERIES)

    def test_predict_before_fit_raises(self, panel):
        _, Z = panel
        with pytest.raises(NotFittedError):
            SSP(_prior()).predict(Z[N_STEPS:])


@pytest.fixture(scope="module")
def drifting_panel() -> tuple[np.ndarray, np.ndarray]:
    """A ``(y, Z)`` panel drawn from the SSP itself: states that walk, ``sigma_h = 0.1`` on every series."""
    n_steps, n_series = 60, 6
    rng = np.random.default_rng(1)
    a = np.array([1.0, 0.4, 0.2]) + np.cumsum(rng.normal(scale=[0.03, 0.01, 0.01], size=(n_steps, 3)), axis=0)
    a[:, 1:] = np.abs(a[:, 1:])
    Z = np.concatenate([np.ones((n_steps, n_series, 1)), rng.uniform(0.5, 1.5, size=(n_steps, n_series, 2))], axis=-1)
    y = np.einsum("tjs,ts->tj", Z, a) + rng.normal(scale=0.1, size=(n_steps, n_series))
    return y, Z


class TestSSPInSample:
    @pytest.mark.parametrize("filter", [EKF(exponent=EXPONENT), Linear()], ids=["ekf", "linear"])
    def test_in_sample_draws_cover_the_training_y(self, drifting_panel, filter):
        y, Z = drifting_panel
        model = SSP(_prior(anchors=False), filter=filter).fit(
            y, Z, mcmc_args={**MCMC_ARGS, "num_warmup": 200, "num_samples": 200}
        )
        draws = model.predict(Z[:0], in_sample=True, noise_embed=True, seed=2)["forecast_samples"].values
        assert draws.shape == (200, *y.shape)
        for level in (0.8, 0.9):
            low, high = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0)
            coverage = ((y >= low) & (y <= high)).mean()
            assert abs(coverage - level) < 0.06, (level, coverage)
        # The smoothed mean alone, without the observation noise, is far too narrow to cover y.
        mean = model.predict(Z[:0], in_sample=True, seed=2)["forecast_samples"].values
        low, high = np.quantile(mean, [0.05, 0.95], axis=0)
        assert ((y >= low) & (y <= high)).mean() < 0.5

    @pytest.mark.parametrize("noise_embed", [True, False])
    @pytest.mark.parametrize("fit_name", ["ekf_fit", "linear_fit"])
    def test_forecast_steps_are_those_of_in_sample_false(self, request, panel, fit_name, noise_embed):
        model = request.getfixturevalue(fit_name)
        _, Z = panel
        forecast = model.predict(Z[N_STEPS:], noise_embed=noise_embed, seed=5)
        both = model.predict(Z[N_STEPS:], noise_embed=noise_embed, seed=5, in_sample=True)
        np.testing.assert_array_equal(both["time"].values, np.arange(N_STEPS + HORIZON))
        np.testing.assert_array_equal(both["in_sample"].values, np.arange(N_STEPS + HORIZON) < N_STEPS)
        xr.testing.assert_identical(both.isel(time=slice(N_STEPS, None)), forecast)
        assert set(both.data_vars) == set(forecast.data_vars)
        assert np.isfinite(both["forecast_samples"].values).all()

    @pytest.mark.parametrize("fit_name", ["ekf_fit", "linear_fit"])
    def test_training_steps_are_the_smoothed_mean_plus_noise(self, request, panel, fit_name):
        model = request.getfixturevalue(fit_name)
        y, Z = panel
        past = model.predict(Z[N_STEPS:N_STEPS], noise_embed=True, seed=5, in_sample=True)
        assert past.sizes["time"] == N_STEPS
        assert past["in_sample"].values.all()
        draw = model.idata_.isel(chain=0, draw=3)
        ss = StateSpace(
            a0=model.filter_prior["a0"].values,
            P0=model._P0,
            Z=Z[:N_STEPS],
            sigma_h=draw["sigma_h"].values,
            sigma_q=draw["sigma_q"].values,
            positivity=model.filter_prior["positivity"].values,
            a_obs=model.filter_prior["a_obs"].values,
            P_obs=model.filter_prior["P_obs"].values,
        )
        at_smooth, _ = model.filter.smooth(ss, jnp.asarray(y[:N_STEPS]))
        mu = np.einsum("tjs,ts->tj", Z[:N_STEPS], model.filter.natural(at_smooth, ss.positivity))
        np.testing.assert_allclose(past["mu_samples"].values[3], mu, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            past["forecast_samples"].values, past["mu_samples"].values + past["eps_samples"].values, atol=1e-12
        )
        # The noise of the training steps has the scale of each draw's sigma_h.
        scale = past["eps_samples"].std(("time", "series")).values / model.idata_["sigma_h"].values[0].mean(-1)
        assert 0.7 < np.median(scale) < 1.3

    def test_transform_callback_applies_to_the_training_steps(self, panel, ekf_fit):
        _, Z = panel
        plain = ekf_fit.predict(Z[N_STEPS:], noise_embed=True, seed=1, in_sample=True)
        doubled = ekf_fit.predict(
            Z[N_STEPS:], noise_embed=True, seed=1, in_sample=True, transform_callback=lambda x: 2 * x
        )
        np.testing.assert_allclose(doubled["forecast_samples"].values, 2 * plain["forecast_samples"].values)
        xr.testing.assert_identical(doubled["mu_samples"], plain["mu_samples"])

    def test_missing_observations(self, panel):
        y, Z = panel
        y_gappy = y[:N_STEPS].copy()
        y_gappy[10:15, 0] = np.nan
        model = SSP(_prior(), filter=EKF(exponent=EXPONENT)).fit(y_gappy, Z[:N_STEPS], mcmc_args=MCMC_ARGS)
        past = model.predict(Z[N_STEPS:N_STEPS], noise_embed=True, in_sample=True)
        assert np.isfinite(past["forecast_samples"].values).all()

    def test_one_series(self, panel):
        y, Z = panel
        prior = _prior(anchors=False).drop_vars("series")
        model = SSP(prior, filter=EKF(exponent=EXPONENT)).fit(y[:N_STEPS, 0], Z[:N_STEPS, 0], mcmc_args=MCMC_ARGS)
        both = model.predict(Z[N_STEPS:, 0], in_sample=True)
        assert both["forecast_samples"].shape == (MCMC_ARGS["num_samples"], N_STEPS + HORIZON, 1)

    def test_user_filter(self, panel):
        y, Z = panel
        model = SSP(_prior(), filter=Damped(), inference=MAP(steps=50)).fit(y[:N_STEPS], Z[:N_STEPS])
        both = model.predict(Z[N_STEPS:], in_sample=True)
        assert set(both.data_vars) == {"forecast_samples", "mu_samples"}
        assert both["forecast_samples"].dims == ("sample", "time", "series")
        assert both.sizes["time"] == N_STEPS + HORIZON
        assert np.isfinite(both["forecast_samples"].values).all()

    def test_user_forecast_with_other_variables_raises(self, panel):
        class Extra(Damped):
            def forecast(self, idata, Z_future, **kwargs):
                forecast = super().forecast(idata, Z_future, **kwargs)
                return forecast.assign(states=forecast["mu_samples"])

        y, Z = panel
        model = SSP(_prior(), filter=Extra(), inference=MAP(steps=10)).fit(y[:N_STEPS], Z[:N_STEPS])
        assert "states" in model.predict(Z[N_STEPS:])
        with pytest.raises(ValueError, match=r"variables \['states'\]"):
            model.predict(Z[N_STEPS:], in_sample=True)


class TestSSPInference:
    def test_nuts_inference_matches_mcmc_args(self, panel, ekf_fit):
        y, Z = panel
        model = SSP(_prior(), filter=EKF(exponent=EXPONENT), inference=NUTSInference(**MCMC_ARGS)).fit(
            y[:N_STEPS], Z[:N_STEPS]
        )
        xr.testing.assert_identical(model.idata_, ekf_fit.idata_)

    @pytest.mark.parametrize("inference", [MAP(steps=200), SVI(steps=200, num_draws=20)], ids=["map", "svi"])
    @pytest.mark.parametrize("filter", [EKF(exponent=EXPONENT), Linear()], ids=["ekf", "linear"])
    def test_svi_and_map_fit_and_predict(self, panel, inference, filter):
        y, Z = panel
        model = SSP(_prior(), filter=filter, inference=inference).fit(y[:N_STEPS], Z[:N_STEPS])
        idata = model.idata_
        assert idata["at"].dims == ("chain", "draw", "time", "state")
        assert idata["sigma_h"].dims == ("chain", "draw", "series")
        assert (idata.sizes["chain"], idata.sizes["draw"]) == (1, inference.num_draws)
        assert idata.attrs["inference"] == inference.name
        assert np.isfinite(idata["at"].values).all()
        forecast = model.predict(Z[N_STEPS:], noise_embed=True)
        assert forecast["forecast_samples"].shape == (inference.num_draws, HORIZON, N_SERIES)
        assert np.isfinite(forecast["forecast_samples"].values).all()

    def test_svi_with_subsample_raises_at_construction(self):
        with pytest.raises(ValueError, match="no series plate"):
            SSP(_prior(), inference=SVI(subsample=1))

    def test_mcmc_args_under_svi_raise(self, panel):
        y, Z = panel
        with pytest.raises(ValueError, match="only applies to NUTS"):
            SSP(_prior(), inference=MAP(steps=10)).fit(y[:N_STEPS], Z[:N_STEPS], mcmc_args=MCMC_ARGS)

    @pytest.mark.parametrize(
        "make", [lambda inf: SSP(_prior(), inference=inf), lambda inf: DLT(0.5, 0.5, 0.8, inference=inf)]
    )
    def test_unaccepted_method_raises_at_construction(self, make):
        with pytest.raises(ValueError, match="accepts inference by"):
            make(object())


class TestSSPValidation:
    @pytest.mark.parametrize("name", ["ekf", "linear"])
    def test_a_filter_name_raises(self, name):
        with pytest.raises(TypeError, match=r"got the name .* pass EKF\(exponent=\.\.\., match=\.\.\.\) or Linear\(\)"):
            SSP(_prior(), filter=name)

    def test_full_P0_with_off_diagonal_entries_raises(self):
        P0 = np.diag(_prior()["P0"].values)
        P0[1, 2] = P0[2, 1] = 0.01
        prior = _prior().assign(P0=(("state", "state_dual"), P0)).assign_coords(state_dual=STATES)
        with pytest.raises(ValueError, match=r"off-diagonal entries, e\.g\. P0\['spend_1', 'spend_2'\] = 0\.01"):
            SSP(prior, filter=Linear())
        with pytest.raises(ValueError, match="off-diagonal"):
            SSP(prior, filter=EKF())

    @pytest.mark.parametrize("filter", [EKF(exponent=EXPONENT), Linear()], ids=["ekf", "linear"])
    def test_full_diagonal_P0_fits_as_the_diagonal_one(self, panel, filter):
        y, Z = panel
        prior = _prior()
        full = prior.assign(P0=(("state", "state_dual"), np.diag(prior["P0"].values))).assign_coords(state_dual=STATES)
        by_full = SSP(full, filter=filter, inference=MAP(steps=50)).fit(y[:N_STEPS], Z[:N_STEPS])
        by_diag = SSP(prior, filter=filter, inference=MAP(steps=50)).fit(y[:N_STEPS], Z[:N_STEPS])
        xr.testing.assert_identical(by_full.idata_, by_diag.idata_)

    def test_prior_without_a_sigma_q_block(self):
        prior = _prior().drop_vars(["sigma_q_alpha_prior", "sigma_q_beta_prior", "sigma_q_scale_prior"])
        with pytest.raises(ValueError, match="sigma_q"):
            SSP(prior)

    def test_sigma_q_block_of_the_wrong_length(self):
        prior = _prior(compressed=False).isel(state=slice(0, 3))
        prior = prior.assign(sigma_q_scale_prior=(("extra",), np.full(4, 0.05)))
        prior = prior.assign(sigma_q_alpha_prior=(("extra",), np.full(4, 2.0)))
        prior = prior.assign(sigma_q_beta_prior=(("extra",), np.full(4, 10.0)))
        with pytest.raises(ValueError, match="shape"):
            SSP(prior, filter=Linear())

    def test_design_with_the_wrong_number_of_states(self, panel):
        y, Z = panel
        with pytest.raises(ValueError, match="states"):
            SSP(_prior()).fit(y[:N_STEPS], Z[:N_STEPS, :, :2])

    def test_design_that_does_not_match_y(self, panel):
        y, Z = panel
        with pytest.raises(ValueError, match="matching y"):
            SSP(_prior()).fit(y[:N_STEPS], Z[: N_STEPS - 1])

    def test_anchors_that_do_not_cover_y(self, panel):
        y, Z = panel
        with pytest.raises(ValueError, match="a_obs"):
            SSP(_prior()).fit(y[: N_STEPS - 1], Z[: N_STEPS - 1])

    def test_constant_series(self, panel):
        y, Z = panel
        y_flat = y[:N_STEPS].copy()
        y_flat[:, 1] = 3.0
        with pytest.raises(ValueError, match="constant"):
            SSP(_prior()).fit(y_flat, Z[:N_STEPS])

    def test_non_finite_design_where_y_is_observed(self, panel):
        y, Z = panel
        Z_bad = Z[:N_STEPS].copy()
        Z_bad[3, 0, 1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            SSP(_prior()).fit(y[:N_STEPS], Z_bad)


class TestForecastTime:
    """Every model's forecast counts ``time`` from the training start and marks the training steps."""

    @pytest.mark.parametrize("name", ["dlt", "ssp"])
    def test_forecast_follows_the_training_steps(self, panel, dlt_y, name):
        model, fit_args, predict_kwargs = _ensemble_cases(panel, dlt_y)[name]
        model.fit(*fit_args)
        n_train = len(fit_args[0])
        assert model.n_train_ == n_train
        forecast = model.predict(**predict_kwargs)
        np.testing.assert_array_equal(forecast["time"].values, n_train + np.arange(HORIZON))
        assert forecast["in_sample"].dims == ("time",)
        assert forecast["in_sample"].dtype == bool
        assert not forecast["in_sample"].values.any()

    def test_n_train_before_fit_raises(self):
        with pytest.raises(NotFittedError, match="fit"):
            SSP(_prior()).n_train_

    def test_ensemble_keeps_the_time_coords(self, panel, dlt_y):
        model, fit_args, predict_kwargs = _ensemble_cases(panel, dlt_y)["dlt"]
        pooled = SeedEnsemble(model, seeds=2).fit(*fit_args).predict(**predict_kwargs)
        np.testing.assert_array_equal(pooled["time"].values, len(dlt_y) + np.arange(HORIZON))
        assert not pooled["in_sample"].values.any()


# ---------------------------------------------------------------------------
# SSP with a user filter
# ---------------------------------------------------------------------------

#: The damping of the custom filter's AR(1) state, ``a_t = PHI * a_{t-1} + eta_t``: not a random walk.
PHI = 0.5


class Damped:
    """A filter of a user's own, with no base class: AR(1) states through the linear kernels' ``T``.

    It forecasts its mean, ``a_{T+h} = PHI**h * a_T``, in the ``forecast_ssp`` layout, and records its calls.
    """

    link = "identity"

    def __init__(self) -> None:
        self.T = jnp.asarray(PHI * np.eye(len(STATES)))
        self.checked: list[StateSpace] = []
        self.forecasts: list[dict] = []

    def check(self, ss):
        self.checked.append(ss)

    def prepare(self, prior):
        return prior

    def filter(self, ss, y, mask=None):
        lp, at, Pt, *_ = kalman_filter_1d_st(logp=True, mask=mask, y=y, T=self.T, **_kernel_kwargs(ss))
        return lp, at, Pt

    def smooth(self, ss, y, mask=None):
        return kalman_rts_smoother_1d_st(mask=mask, y=y, T=self.T, **_kernel_kwargs(ss))

    def natural(self, a, positivity):
        return a

    def forecast(self, idata, Z_future, *, method="replay", noise_embed=False, transform_callback=None, seed=0):
        self.forecasts.append(
            {"method": method, "noise_embed": noise_embed, "transform_callback": transform_callback, "seed": seed}
        )
        at = idata["at"].values
        a_last = at[:, :, -1, :].reshape(-1, at.shape[-1])
        decay = PHI ** np.arange(1, Z_future.shape[0] + 1)
        mu = np.einsum("hjk,shk->shj", Z_future, decay[None, :, None] * a_last[:, None, :])
        dims = ("sample", "time", "series")
        return xr.Dataset({"forecast_samples": (dims, mu), "mu_samples": (dims, mu)})


def _kernel_kwargs(ss: StateSpace) -> dict:
    """The keyword arguments of a multi-series kernel, read from ``ss`` with ``P0`` as a matrix."""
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


class TestSSPUserFilter:
    def test_filter_without_a_base_class_fits_and_forecasts(self, panel):
        from bunobee.models.ssp import forecast_ssp

        y, Z = panel
        damped = Damped()
        assert Damped.__mro__ == (Damped, object)
        assert isinstance(damped, Filter)
        model = SSP(_prior(), filter=damped, inference=MAP(steps=50)).fit(y[:N_STEPS], Z[:N_STEPS])
        assert model.filter is damped
        assert model.idata_.attrs == {"link": "identity", "filter": "Damped", "inference": "MAP"}
        assert np.isfinite(model.idata_["at"].values).all()

        forecast = model.predict(Z[N_STEPS:], method="filter", noise_embed=True, seed=3)
        assert damped.forecasts == [{"method": "filter", "noise_embed": True, "transform_callback": None, "seed": 3}]
        expected = Damped().forecast(model.idata_, Z[N_STEPS:])
        xr.testing.assert_identical(forecast, model._with_time(expected))
        np.testing.assert_array_equal(forecast.time, N_STEPS + np.arange(HORIZON))
        # The damped mean decays toward zero; the random walk forecast_ssp would run holds the last state.
        random_walk = forecast_ssp(model.idata_, Z[N_STEPS:])
        assert not np.allclose(forecast["mu_samples"].values, random_walk["mu_samples"].values)
        # The damped fit is not the random-walk one.
        linear = SSP(_prior(), filter=Linear(), inference=MAP(steps=50)).fit(y[:N_STEPS], Z[:N_STEPS])
        assert not np.allclose(model.idata_["at"].values, linear.idata_["at"].values)

    def test_check_sees_the_fit_state_space(self, panel):
        y, Z = panel
        damped = Damped()
        model = SSP(_prior(), filter=damped, inference=MAP(steps=10)).fit(y[:N_STEPS], Z[:N_STEPS])
        (ss,) = damped.checked
        assert isinstance(ss, StateSpace)
        assert (ss.n_states, ss.n_series, ss.n_steps) == (len(STATES), N_SERIES, N_STEPS)
        np.testing.assert_array_equal(ss.P0, _prior()["P0"].values)
        np.testing.assert_array_equal(ss.Z, Z[:N_STEPS])
        np.testing.assert_allclose(ss.sigma_h, np.std(y[:N_STEPS], axis=0))
        np.testing.assert_allclose(ss.sigma_q, [0.05, 0.05, 0.05])
        assert model.is_fitted

    def test_built_in_check_rejects_the_fit(self, panel):
        y, Z = panel
        prior = _prior().assign(a0=(("state",), np.array([1.0, -0.3, 0.3])))
        model = SSP(prior, filter=Linear(), inference=MAP(steps=10))
        with pytest.raises(ValueError, match="negative a0"):
            model.fit(y[:N_STEPS], Z[:N_STEPS])
        assert not model.is_fitted

    def test_prepare_with_off_diagonal_P0_raises(self):
        class Correlating(Damped):
            def prepare(self, prior):
                P0 = np.full((len(STATES), len(STATES)), 0.01) + np.diag(prior["P0"].values)
                return prior.assign(P0=(("state", "state_dual"), P0)).assign_coords(state_dual=STATES)

        with pytest.raises(ValueError, match=r"the prior Correlating\.prepare returned has a full P0"):
            SSP(_prior(), filter=Correlating())

    def test_filter_missing_a_method_raises(self):
        class NoForecast:
            link = "identity"
            check = prepare = filter = smooth = natural = Damped.check

        with pytest.raises(TypeError, match=r"NoForecast lacks \['forecast'\]"):
            SSP(_prior(), filter=NoForecast())
        with pytest.raises(TypeError, match="lacks"):
            SSP(_prior(), filter=kalman_filter_1d_st)


# ---------------------------------------------------------------------------
# SeedEnsemble
# ---------------------------------------------------------------------------

ENSEMBLE_SVI = SVI(steps=100, num_draws=10)


def _ensemble_cases(panel, dlt_y):
    """Per model class: the unfitted model, its ``fit`` arguments and its ``predict`` arguments."""
    y, Z = panel
    return {
        "dlt": (DLT(0.5, 0.5, 0.8, inference=ENSEMBLE_SVI), (dlt_y,), {"horizon": HORIZON}),
        "ssp": (
            SSP(_prior(), filter=Linear(), inference=ENSEMBLE_SVI),
            (y[:N_STEPS], Z[:N_STEPS]),
            {"Z_future": Z[N_STEPS:]},
        ),
    }


class TestSeedEnsemble:
    @pytest.mark.parametrize("name", ["dlt", "ssp"])
    def test_pools_the_draws_of_every_fit(self, panel, dlt_y, name):
        model, fit_args, predict_kwargs = _ensemble_cases(panel, dlt_y)[name]
        ensemble = SeedEnsemble(model, seeds=[4, 7, 9]).fit(*fit_args)
        assert not model.is_fitted
        pooled = ensemble.predict(**predict_kwargs, seed=2)

        n = ENSEMBLE_SVI.num_draws
        assert pooled["forecast_samples"].dims == ("sample", "time", "series")
        assert pooled.sizes["sample"] == 3 * n
        np.testing.assert_array_equal(pooled["sample"].values, np.arange(3 * n))
        np.testing.assert_array_equal(pooled["fit_seed"].values, np.repeat([4, 7, 9], n))
        for i, (seed, member) in enumerate(zip([4, 7, 9], ensemble.members_)):
            alone = copy.deepcopy(model).fit(*fit_args, seed=seed)
            xr.testing.assert_identical(member.idata_, alone.idata_)
            block = pooled.isel(sample=slice(i * n, (i + 1) * n)).drop_vars(["sample", "fit_seed"])
            xr.testing.assert_identical(block, alone.predict(**predict_kwargs, seed=2 + i).drop_vars("sample"))
        first, second = (pooled["forecast_samples"].isel(sample=slice(k * n, (k + 1) * n)).values for k in (0, 1))
        assert not np.array_equal(first, second)

    def test_an_int_is_the_first_seeds(self, dlt_y):
        ensemble = SeedEnsemble(DLT(0.5, 0.5, 0.8, inference=MAP(steps=20)), seeds=2)
        assert ensemble.seeds == (0, 1)
        assert not ensemble.is_fitted
        ensemble.fit(dlt_y)
        assert ensemble.is_fitted and len(ensemble.members_) == 2

    def test_failed_refit_keeps_the_previous_fits(self, dlt_y, monkeypatch):
        ensemble = SeedEnsemble(DLT(0.5, 0.5, 0.8, inference=MAP(steps=20)), seeds=2).fit(dlt_y)
        before = ensemble.members_
        fit = DLT.fit

        def _second_fails(self, *args, seed, **kwargs):
            if seed == 1:
                raise RuntimeError("fit failed")
            return fit(self, *args, seed=seed, **kwargs)

        monkeypatch.setattr(DLT, "fit", _second_fails)
        with pytest.raises(RuntimeError, match="fit failed"):
            ensemble.fit(dlt_y)
        assert ensemble.members_ is before

    def test_predict_before_fit_raises(self):
        with pytest.raises(NotFittedError, match="fit"):
            SeedEnsemble(DLT(0.5, 0.5, 0.8)).predict(horizon=10)

    def test_seed_in_fit_raises(self, dlt_y):
        with pytest.raises(TypeError, match="seed"):
            SeedEnsemble(DLT(0.5, 0.5, 0.8)).fit(dlt_y, seed=1)

    @pytest.mark.parametrize("seeds", [0, -1, [], [1, 1], [0, 1.5], "012", True, None], ids=str)
    def test_bad_seeds_raise(self, seeds):
        with pytest.raises(ValueError, match="seeds"):
            SeedEnsemble(DLT(0.5, 0.5, 0.8), seeds=seeds)

    def test_non_forecaster_raises(self):
        with pytest.raises(TypeError, match="Forecaster"):
            SeedEnsemble(object())

    def test_exported_from_models(self):
        import bunobee.models

        assert bunobee.models.SeedEnsemble is SeedEnsemble
