"""Tests for the :class:`~bunobee.models.ssp.filters.Filter` protocol and its :class:`EKF` / :class:`Linear` filters.

Acceptance criteria of issue #213:

1. ``EKF`` and ``Linear`` filter to the same log likelihood and states as today's kernels.
2. ``EKF.prepare`` is today's a-space transform; ``Linear.prepare`` returns the prior as is.
3. A filter's ``forecast`` matches ``forecast_ssp`` with its link.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from bunobee.models.ssp import EKF, SSP, Filter, Linear, StateSpace, a_to_lam, forecast_ssp, transform_to_ekf_st
from bunobee.models.ssp.forecast import EXP_CLIP
from bunobee.models.ssp.kalman_1d_st import kalman_filter_1d_st, kalman_rts_smoother_1d_st
from bunobee.models.ssp.kalman_1d_st_ekf import kalman_filter_1d_ekf_st, kalman_rts_smoother_1d_ekf_st

jax.config.update("jax_enable_x64", True)

N_STEPS, N_SERIES, N_STATES = 10, 2, 3
POSITIVITY = np.array([False, True, True])


def _state_space(*, fusion: bool = False, a0=None) -> StateSpace:
    """A small deterministic state space: a level and two positive states shared by two series."""
    rng = np.random.default_rng(1)
    Z = np.concatenate([np.ones((N_STEPS, N_SERIES, 1)), rng.uniform(0.5, 1.5, (N_STEPS, N_SERIES, 2))], axis=-1)
    a_obs = P_obs = None
    if fusion:
        a_obs = np.zeros((N_STEPS, N_STATES))
        P_obs = np.full((N_STEPS, N_STATES), np.inf)
        a_obs[3, 1], P_obs[3, 1] = 0.25, 0.01
    return StateSpace(
        a0=np.array([1.0, 0.3, 0.2]) if a0 is None else a0,
        P0=np.array([0.5, 0.05, 0.05]),
        Z=Z,
        sigma_h=np.array([0.1, 0.15]),
        sigma_q=np.array([0.02, 0.01, 0.01]),
        positivity=POSITIVITY,
        a_obs=a_obs,
        P_obs=P_obs,
    )


def _y(ss: StateSpace) -> jnp.ndarray:
    rng = np.random.default_rng(2)
    return jnp.asarray(np.einsum("tjs,s->tj", np.asarray(ss.Z), [1.0, 0.4, 0.2]) + rng.normal(0, 0.1, (N_STEPS, 2)))


def _mask() -> jnp.ndarray:
    mask = np.ones((N_STEPS, N_SERIES), dtype=bool)
    mask[4, 0] = mask[7] = False
    return jnp.asarray(mask)


def _kernel_kwargs(ss: StateSpace) -> dict:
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


def _prior(*, full_P0: bool = False) -> xr.Dataset:
    """Natural-scale SSP prior over three states with a per-state truncated-normal ``sigma_q`` block."""
    P0 = np.array([0.5, 0.05, 0.05])
    data = {
        "a0": (("state",), np.array([1.0, 0.3, 0.2])),
        "P0": (("state", "state_dual"), np.diag(P0)) if full_P0 else (("state",), P0),
        "positivity": (("state",), POSITIVITY),
        "sigma_q_loc_prior": (("state",), np.full(N_STATES, 0.01)),
        "sigma_q_scale_prior": (("state",), np.full(N_STATES, 0.01)),
    }
    coords = {"state": ["level", "a", "b"]}
    if full_P0:
        coords["state_dual"] = coords["state"]
    return xr.Dataset(data, coords=coords).assign_attrs(sigma_q_family="truncated_normal")


def _idata(*, link: str | None = None, exponent: float | None = None, positive: bool = False) -> xr.Dataset:
    """A synthetic posterior with the sites ``forecast_ssp`` reads."""
    rng = np.random.default_rng(3)
    at = rng.normal(0.0, 0.5, size=(2, 20, N_STEPS, N_STATES))
    if positive:
        at = np.abs(at) + 0.1
    ds = xr.Dataset(
        {
            "at": (("chain", "draw", "time", "state"), at),
            "sigma_q": (("chain", "draw", "state"), np.full((2, 20, N_STATES), 0.05)),
            "sigma_h": (("chain", "draw", "series"), np.full((2, 20, N_SERIES), 0.1)),
            "positivity": (("state",), POSITIVITY),
        }
    )
    attrs = {k: v for k, v in (("link", link), ("exponent", exponent)) if v is not None}
    return ds.assign_attrs(attrs)


def _z_future(horizon: int = 5) -> np.ndarray:
    rng = np.random.default_rng(4)
    return np.concatenate([np.ones((horizon, N_SERIES, 1)), rng.uniform(0.5, 1.5, (horizon, N_SERIES, 2))], axis=-1)


# ---------------------------------------------------------------------------
# Protocol and construction
# ---------------------------------------------------------------------------


class TestProtocol:
    def test_builtins_are_filters(self):
        assert isinstance(EKF(), Filter)
        assert isinstance(Linear(), Filter)

    def test_links(self):
        assert EKF().link == "exp"
        assert Linear().link == "identity"

    def test_object_without_the_methods_is_not_a_filter(self):
        assert not isinstance(object(), Filter)

    def test_users_own_filter_needs_no_base_class(self):
        class Mine:
            link = "identity"

            def check(self, ss): ...

            def prepare(self, prior):
                return prior

            def filter(self, ss, y, mask=None): ...

            def smooth(self, ss, y, mask=None): ...

            def natural(self, a, positivity):
                return a

            def forecast(self, idata, Z_future, **kwargs): ...

        assert isinstance(Mine(), Filter)

    def test_ekf_defaults_and_frozen(self):
        ekf = EKF()
        assert (ekf.exponent, ekf.match) == (0.5, "mean")
        with pytest.raises(dataclasses.FrozenInstanceError):
            ekf.exponent = 1.0

    @pytest.mark.parametrize("exponent", [0.0, -1.0, np.inf, np.nan])
    def test_ekf_rejects_bad_exponent(self, exponent):
        with pytest.raises(ValueError, match="exponent must be a positive"):
            EKF(exponent=exponent)

    def test_ekf_rejects_bad_match(self):
        with pytest.raises(ValueError, match="unknown match mode"):
            EKF(match="mode")


# ---------------------------------------------------------------------------
# 1. filter and smooth match today's kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("masked", [False, True])
class TestFilterMatchesKernels:
    def test_ekf_filter(self, fusion, masked):
        ss = _state_space(fusion=fusion)
        y, mask = _y(ss), _mask() if masked else None
        ekf = EKF(exponent=0.7)
        lp, at, Pt = ekf.filter(ss, y, mask)
        lp_k, at_k, Pt_k, *_ = kalman_filter_1d_ekf_st(y=y, logp=True, exponent=0.7, mask=mask, **_kernel_kwargs(ss))
        np.testing.assert_array_equal(lp, lp_k)
        np.testing.assert_array_equal(at, at_k)
        np.testing.assert_array_equal(Pt, Pt_k)

    def test_linear_filter(self, fusion, masked):
        ss = _state_space(fusion=fusion)
        y, mask = _y(ss), _mask() if masked else None
        lp, at, Pt = Linear().filter(ss, y, mask)
        lp_k, at_k, Pt_k, *_ = kalman_filter_1d_st(y=y, logp=True, mask=mask, **_kernel_kwargs(ss))
        np.testing.assert_array_equal(lp, lp_k)
        np.testing.assert_array_equal(at, at_k)
        np.testing.assert_array_equal(Pt, Pt_k)

    def test_ekf_smooth(self, fusion, masked):
        ss = _state_space(fusion=fusion)
        y, mask = _y(ss), _mask() if masked else None
        at_s, Pt_s = EKF(exponent=0.7).smooth(ss, y, mask)
        at_k, Pt_k = kalman_rts_smoother_1d_ekf_st(y=y, exponent=0.7, mask=mask, **_kernel_kwargs(ss))
        np.testing.assert_array_equal(at_s, at_k)
        np.testing.assert_array_equal(Pt_s, Pt_k)

    def test_linear_smooth(self, fusion, masked):
        ss = _state_space(fusion=fusion)
        y, mask = _y(ss), _mask() if masked else None
        at_s, Pt_s = Linear().smooth(ss, y, mask)
        at_k, Pt_k = kalman_rts_smoother_1d_st(y=y, mask=mask, **_kernel_kwargs(ss))
        np.testing.assert_array_equal(at_s, at_k)
        np.testing.assert_array_equal(Pt_s, Pt_k)


class TestFilterShapes:
    @pytest.mark.parametrize("flt", [EKF(), Linear()])
    def test_shapes(self, flt):
        ss = _state_space()
        lp, at, Pt = flt.filter(ss, _y(ss))
        assert np.shape(lp) == ()
        assert at.shape == (N_STEPS, N_STATES)
        assert Pt.shape == (N_STEPS, N_STATES, N_STATES)
        at_s, Pt_s = flt.smooth(ss, _y(ss))
        assert at_s.shape == (N_STEPS, N_STATES)
        assert Pt_s.shape == (N_STEPS, N_STATES, N_STATES)

    @pytest.mark.parametrize("flt", [EKF(), Linear()])
    def test_jit(self, flt):
        """The state space is a pytree, so the filter and its check run under ``jax.jit``."""
        ss = _state_space(fusion=True)
        y = _y(ss)

        @jax.jit
        def run(ss, y):
            flt.check(ss)
            return flt.filter(ss, y)

        lp, at, _ = run(ss, y)
        lp_eager, at_eager, _ = flt.filter(ss, y)
        np.testing.assert_allclose(lp, lp_eager, rtol=1e-10)
        np.testing.assert_allclose(at, at_eager, rtol=1e-10, atol=1e-12)

    @pytest.mark.parametrize("flt", [EKF(), Linear()])
    def test_grad_of_log_likelihood(self, flt):
        ss = _state_space()
        y = _y(ss)

        def lp_of(sigma_h):
            return flt.filter(dataclasses.replace(ss, sigma_h=sigma_h), y)[0]

        grad = jax.grad(lp_of)(ss.sigma_h)
        assert grad.shape == (N_SERIES,)
        assert np.isfinite(grad).all()


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


class TestCheck:
    @pytest.mark.parametrize("flt", [EKF(), Linear()])
    def test_accepts_a_valid_state_space(self, flt):
        flt.check(_state_space(fusion=True))

    @pytest.mark.parametrize("flt", [EKF(), Linear()])
    def test_rejects_a_non_state_space(self, flt):
        with pytest.raises(TypeError, match="expected a StateSpace"):
            flt.check({"a0": np.zeros(3)})

    @pytest.mark.parametrize("flt", [EKF(), Linear()])
    def test_rejects_non_finite_a0(self, flt):
        with pytest.raises(ValueError, match="a0 must be finite"):
            flt.check(_state_space(a0=np.array([np.nan, 0.3, 0.2])))

    @pytest.mark.parametrize("flt", [EKF(), Linear()])
    def test_rejects_negative_P0(self, flt):
        ss = dataclasses.replace(_state_space(), P0=np.array([0.5, -0.1, 0.05]))
        with pytest.raises(ValueError, match="P0 must be finite and non-negative"):
            flt.check(ss)

    def test_linear_rejects_a_negative_positivity_start(self):
        ss = _state_space(a0=np.array([-1.0, -0.5, 0.2]))
        with pytest.raises(ValueError, match=r"positivity states \[1\] have a negative a0"):
            Linear().check(ss)

    def test_ekf_accepts_a_negative_log_intensity(self):
        EKF().check(_state_space(a0=np.array([-1.0, -0.5, 0.2])))


# ---------------------------------------------------------------------------
# 2. prepare
# ---------------------------------------------------------------------------


class TestPrepare:
    @pytest.mark.parametrize("match", ["mean", "median", "linearize"])
    @pytest.mark.parametrize("full_P0", [False, True])
    def test_ekf_prepare_is_todays_transform(self, match, full_P0):
        prior = _prior(full_P0=full_P0)
        prepared = EKF(exponent=0.7, match=match).prepare(prior)
        expected = transform_to_ekf_st(_prior(full_P0=True), 0.7, match)
        xr.testing.assert_identical(prepared, expected)

    def test_ekf_prepare_matches_ssp_filter_prior(self):
        prior = _prior()
        xr.testing.assert_identical(
            EKF(exponent=0.7, match="median").prepare(prior),
            SSP(prior, filter="ekf", exponent=0.7, match="median").filter_prior,
        )

    def test_linear_prepare_returns_the_prior_as_is(self):
        prior = _prior()
        assert Linear().prepare(prior) is prior


# ---------------------------------------------------------------------------
# natural
# ---------------------------------------------------------------------------


class TestNatural:
    def test_ekf_natural_matches_a_to_lam_with_the_filter_clip(self):
        a = np.random.default_rng(5).normal(0, 20, size=(4, N_STEPS, N_STATES))
        got = EKF(exponent=0.7).natural(a, POSITIVITY)
        np.testing.assert_allclose(got, a_to_lam(a, 0.7, POSITIVITY, clip=EXP_CLIP), rtol=1e-12)

    def test_ekf_natural_traces(self):
        a = jnp.linspace(-1.0, 1.0, N_STATES)
        got = jax.jit(EKF().natural)(a, jnp.asarray(POSITIVITY))
        np.testing.assert_allclose(got, a_to_lam(np.asarray(a), 0.5, POSITIVITY, clip=EXP_CLIP), rtol=1e-12)

    def test_linear_natural_is_the_identity(self):
        a = np.random.default_rng(5).normal(size=(N_STEPS, N_STATES))
        np.testing.assert_array_equal(Linear().natural(a, POSITIVITY), a)


# ---------------------------------------------------------------------------
# 3. forecast matches forecast_ssp with the filter's link
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["replay", "filter"])
@pytest.mark.parametrize("noise_embed", [False, True])
class TestForecastMatchesForecastSsp:
    def test_ekf(self, method, noise_embed):
        idata, Z_future = _idata(), _z_future()
        kwargs = {"method": method, "noise_embed": noise_embed, "transform_callback": np.exp, "seed": 7}
        got = EKF(exponent=0.7).forecast(idata, Z_future, **kwargs)
        expected = forecast_ssp(idata, Z_future, link="exp", exponent=0.7, **kwargs)
        xr.testing.assert_identical(got, expected)

    def test_linear(self, method, noise_embed):
        idata, Z_future = _idata(positive=True), _z_future()
        kwargs = {"method": method, "noise_embed": noise_embed, "transform_callback": None, "seed": 7}
        got = Linear().forecast(idata, Z_future, **kwargs)
        expected = forecast_ssp(idata, Z_future, link="identity", **kwargs)
        xr.testing.assert_identical(got, expected)


class TestForecastAttrs:
    def test_ekf_accepts_matching_attrs(self):
        idata = _idata(link="exp", exponent=0.7)
        got = EKF(exponent=0.7).forecast(idata, _z_future())
        xr.testing.assert_identical(got, forecast_ssp(idata, _z_future(), link="exp", exponent=0.7))

    def test_ekf_rejects_a_linear_posterior(self):
        with pytest.raises(ValueError, match="attrs\\['link'\\] is 'identity'"):
            EKF().forecast(_idata(link="identity"), _z_future())

    def test_ekf_rejects_another_exponent(self):
        with pytest.raises(ValueError, match="attrs\\['exponent'\\] is 1.0"):
            EKF(exponent=0.5).forecast(_idata(link="exp", exponent=1.0), _z_future())

    def test_linear_rejects_an_ekf_posterior(self):
        with pytest.raises(ValueError, match="attrs\\['link'\\] is 'exp'"):
            Linear().forecast(_idata(link="exp", positive=True), _z_future())

    def test_linear_ignores_the_exponent_attr(self):
        """Today's SSP records ``exponent`` under ``filter="linear"`` too; it does not bind the linear forecast."""
        idata = _idata(link="identity", exponent=0.5, positive=True)
        got = Linear().forecast(idata, _z_future())
        xr.testing.assert_identical(got, forecast_ssp(idata, _z_future(), link="identity"))
