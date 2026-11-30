from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bunobee.models.ssp.kalman_1d import (
    kalman_dk_smoother_1d,
    kalman_filter_1d,
    kalman_rts_smoother_1d,
)
from bunobee.models.ssp.kalman_1d_ekf import (
    kalman_dk_smoother_1d_ekf,
    kalman_filter_1d_ekf,
    kalman_rts_smoother_1d_ekf,
)
from bunobee.models.ssp.kalman_1d_st import kalman_rts_smoother_1d_st
from bunobee.models.ssp.kalman_1d_st_ekf import kalman_filter_1d_ekf_st, kalman_rts_smoother_1d_ekf_st

jax.config.update("jax_enable_x64", True)


def _run_filter_case() -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Build a deterministic filter run that exercises disclosure and positivity flags."""
    a0 = jnp.array([0.1, 0.2, 0.15])
    P0 = jnp.array([0.8, 0.3, 0.25])
    sigma_h = jnp.array(0.05)
    sigma_q = jnp.array([0.02, 0.01, 0.015])
    positivity = jnp.array([False, True, True])

    Z = jnp.array(
        [
            [1.0, 0.4, 0.2],
            [1.0, 0.3, 0.25],
            [1.0, 0.5, 0.1],
            [1.0, 0.2, 0.35],
            [1.0, 0.45, 0.15],
            [1.0, 0.25, 0.3],
        ]
    )
    y = jnp.array([0.24, 0.23, 0.27, 0.21, 0.265, 0.225])

    a_obs = jnp.zeros_like(Z)
    P_obs = jnp.full_like(Z, jnp.inf)
    a_obs = a_obs.at[2, 1].set(0.22)
    P_obs = P_obs.at[2, 1].set(0.01)
    a_obs = a_obs.at[4, 2].set(0.18)
    P_obs = P_obs.at[4, 2].set(0.02)

    _, at, Pt, vt, Ft, Kt = kalman_filter_1d(
        a0=a0,
        P0=P0,
        Z=Z,
        sigma_h=sigma_h,
        sigma_q=sigma_q,
        y=y,
        logp=True,
        a_obs=a_obs,
        P_obs=P_obs,
        positivity=positivity,
    )
    return at, Pt, vt, Ft, Kt, Z, a0, P0, a_obs, P_obs, sigma_q


def test_rts_matches_dk_smoothed_mean() -> None:
    """RTS and D&K should agree on the smoothed state mean for the linear model."""
    at, Pt, vt, Ft, Kt, Z, a0, P0, a_obs, P_obs, sigma_q = _run_filter_case()

    at_dk = kalman_dk_smoother_1d(
        at=at,
        Pt=Pt,
        vt=vt,
        Ft=Ft,
        Kt=Kt,
        Z=Z,
        a0=a0,
        P0=P0,
        a_obs=a_obs,
        P_obs=P_obs,
    )
    at_rts, _ = kalman_rts_smoother_1d(
        at=at,
        Pt=Pt,
        sigma_q=sigma_q,
    )

    assert jnp.allclose(at_rts, at_dk, atol=1e-8)


def test_rts_smoothed_variance_respects_filter_posterior_bound() -> None:
    """RTS variance must end at the filter posterior and not exceed it earlier."""
    at, Pt, _, _, _, _, _, _, _, _, sigma_q = _run_filter_case()

    _, Pt_smooth = kalman_rts_smoother_1d(
        at=at,
        Pt=Pt,
        sigma_q=sigma_q,
    )
    P_filt = Pt - jnp.square(sigma_q)

    assert jnp.allclose(Pt_smooth[-1], P_filt[-1], atol=1e-10)
    assert jnp.all(Pt_smooth[:-1] <= P_filt[:-1] + 1e-10)


def test_ekf_rts_matches_dk_in_fully_linear_limit() -> None:
    """The EKF RTS smoother should collapse to D&K when all states are linear."""
    a0 = jnp.array([0.1, 0.2, 0.15])
    P0 = jnp.array([0.8, 0.3, 0.25])
    sigma_h = jnp.array(0.05)
    sigma_q = jnp.array([0.02, 0.01, 0.015])
    positivity = jnp.zeros(3, dtype=bool)

    Z = jnp.array(
        [
            [1.0, 0.4, 0.2],
            [1.0, 0.3, 0.25],
            [1.0, 0.5, 0.1],
            [1.0, 0.2, 0.35],
            [1.0, 0.45, 0.15],
            [1.0, 0.25, 0.3],
        ]
    )
    y = jnp.array([0.24, 0.23, 0.27, 0.21, 0.265, 0.225])

    a_obs = jnp.zeros_like(Z)
    P_obs = jnp.full_like(Z, jnp.inf)
    a_obs = a_obs.at[2, 1].set(0.22)
    P_obs = P_obs.at[2, 1].set(0.01)
    a_obs = a_obs.at[4, 2].set(0.18)
    P_obs = P_obs.at[4, 2].set(0.02)

    _, at_ekf, Pt_ekf, vt_ekf, Ft_ekf, Kt_ekf = kalman_filter_1d_ekf(
        a0=a0,
        P0=P0,
        Z=Z,
        sigma_h=sigma_h,
        sigma_q=sigma_q,
        y=y,
        logp=True,
        exponent=0.5,
        positivity=positivity,
        a_obs=a_obs,
        P_obs=P_obs,
    )
    at_dk = kalman_dk_smoother_1d_ekf(
        at=at_ekf,
        Pt=Pt_ekf,
        vt=vt_ekf,
        Ft=Ft_ekf,
        Kt=Kt_ekf,
        Z=Z,
        a0=a0,
        P0=P0,
        sigma_q=sigma_q,
        exponent=0.5,
        positivity=positivity,
        a_obs=a_obs,
        P_obs=P_obs,
    )
    at_rts, Pt_rts = kalman_rts_smoother_1d_ekf(
        at=at_ekf,
        Pt=Pt_ekf,
        sigma_q=sigma_q,
    )

    assert jnp.allclose(at_rts, at_dk, atol=1e-8)
    assert jnp.allclose(Pt_rts[-1], Pt_ekf[-1], atol=1e-10)
    assert jnp.all(Pt_rts[:-1] <= Pt_ekf[:-1] + 1e-10)


def test_ekf_rts_matches_linear_rts_in_fully_linear_limit() -> None:
    """The EKF RTS smoother should match the linear RTS smoother when linearised away."""
    a0 = jnp.array([0.1, 0.2, 0.15])
    P0 = jnp.array([0.8, 0.3, 0.25])
    sigma_h = jnp.array(0.05)
    sigma_q = jnp.array([0.02, 0.01, 0.015])
    positivity = jnp.zeros(3, dtype=bool)

    Z = jnp.array(
        [
            [1.0, 0.4, 0.2],
            [1.0, 0.3, 0.25],
            [1.0, 0.5, 0.1],
            [1.0, 0.2, 0.35],
            [1.0, 0.45, 0.15],
            [1.0, 0.25, 0.3],
        ]
    )
    y = jnp.array([0.24, 0.23, 0.27, 0.21, 0.265, 0.225])

    a_obs = jnp.zeros_like(Z)
    P_obs = jnp.full_like(Z, jnp.inf)
    a_obs = a_obs.at[2, 1].set(0.22)
    P_obs = P_obs.at[2, 1].set(0.01)
    a_obs = a_obs.at[4, 2].set(0.18)
    P_obs = P_obs.at[4, 2].set(0.02)

    _, at_lin, Pt_lin, _, _, _ = kalman_filter_1d(
        a0=a0,
        P0=P0,
        Z=Z,
        sigma_h=sigma_h,
        sigma_q=sigma_q,
        y=y,
        logp=True,
        a_obs=a_obs,
        P_obs=P_obs,
        positivity=positivity,
    )
    _, at_ekf, Pt_ekf, _, _, _ = kalman_filter_1d_ekf(
        a0=a0,
        P0=P0,
        Z=Z,
        sigma_h=sigma_h,
        sigma_q=sigma_q,
        y=y,
        logp=True,
        exponent=0.5,
        positivity=positivity,
        a_obs=a_obs,
        P_obs=P_obs,
    )
    at_rts_lin, Pt_rts_lin = kalman_rts_smoother_1d(
        at=at_lin,
        Pt=Pt_lin,
        sigma_q=sigma_q,
    )
    at_rts_ekf, Pt_rts_ekf = kalman_rts_smoother_1d_ekf(
        at=at_ekf,
        Pt=Pt_ekf,
        sigma_q=sigma_q,
    )

    assert jnp.allclose(at_lin, at_ekf, atol=2e-5)
    assert jnp.allclose(Pt_lin - jnp.square(sigma_q), Pt_ekf, atol=3e-4)
    assert jnp.allclose(at_rts_lin, at_rts_ekf, atol=1e-5)
    assert jnp.allclose(Pt_rts_lin, Pt_rts_ekf, atol=2e-6)


ST_STEPS = 8
ST_SERIES = 2
ST_STATES = 3


def _ekf_st_case(fused: bool, masked: bool) -> dict[str, jnp.ndarray]:
    """A three-state, two-series run of the multi-series EKF, optionally with fusion and a mask."""
    rng = np.random.default_rng(212)
    Z = np.concatenate(
        [np.ones((ST_STEPS, ST_SERIES, 1)), rng.uniform(0.2, 1.0, (ST_STEPS, ST_SERIES, ST_STATES - 1))], axis=-1
    )
    case = dict(
        a0=jnp.array([0.3, 0.1, -0.2]),
        P0=jnp.array([[0.5, 0.05, 0.0], [0.05, 0.3, 0.02], [0.0, 0.02, 0.4]]),
        Z=jnp.asarray(Z),
        sigma_h=jnp.array([0.2, 0.3]),
        sigma_q=jnp.array([0.05, 0.1, 0.08]),
        y=jnp.asarray(rng.normal(1.2, 0.4, (ST_STEPS, ST_SERIES))),
    )
    if fused:
        a_obs = jnp.zeros((ST_STEPS, ST_STATES)).at[2, 1].set(0.25).at[5, 2].set(-0.1)
        P_obs = jnp.full((ST_STEPS, ST_STATES), jnp.inf).at[2, 1].set(0.01).at[5, 2].set(0.02)
        case.update(a_obs=a_obs, P_obs=P_obs)
    if masked:
        case["mask"] = jnp.ones((ST_STEPS, ST_SERIES), dtype=bool).at[3, 1].set(False).at[6].set(False)
    return case


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_ekf_st_rts_matches_linear_st_rts_without_positivity(fused: bool, masked: bool) -> None:
    """With no positivity states the EKF-st smoother equals ``kalman_rts_smoother_1d_st``.

    The EKF-st filter adds the process noise before step 0, the linear one does not, so the linear
    smoother gets ``P0 + diag(σ_q²)``, the same alignment as the filter test.
    """
    case = _ekf_st_case(fused=fused, masked=masked)
    at_ekf, Pt_ekf = kalman_rts_smoother_1d_ekf_st(**case, positivity=jnp.zeros(ST_STATES, dtype=bool))
    linear = dict(case, P0=case["P0"] + jnp.diag(jnp.square(case["sigma_q"])))
    at_lin, Pt_lin = kalman_rts_smoother_1d_st(**linear)

    assert at_ekf.shape == (ST_STEPS, ST_STATES)
    assert Pt_ekf.shape == (ST_STEPS, ST_STATES, ST_STATES)
    np.testing.assert_allclose(at_ekf, at_lin, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(Pt_ekf, Pt_lin, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("positivity", [None, jnp.array([False, True, True])])
@pytest.mark.parametrize("fused", [False, True])
def test_ekf_st_rts_last_step_equals_filtered(positivity: jnp.ndarray | None, fused: bool) -> None:
    """The smoothed state at the last step is the filtered one, nonlinear states included."""
    case = _ekf_st_case(fused=fused, masked=True)
    _, at, Pt, _, _, _ = kalman_filter_1d_ekf_st(**case, positivity=positivity)
    at_smooth, Pt_smooth = kalman_rts_smoother_1d_ekf_st(**case, positivity=positivity)

    np.testing.assert_array_equal(at_smooth[-1], at[-1])
    np.testing.assert_array_equal(Pt_smooth[-1], Pt[-1])
    # Conditioning on later steps can only shrink the variance; earlier steps do move.
    diag = jnp.diagonal(Pt_smooth, axis1=1, axis2=2)
    assert bool(jnp.all(diag <= jnp.diagonal(Pt, axis1=1, axis2=2) + 1e-12))
    assert not jnp.allclose(at_smooth[:-1], at[:-1])


def test_ekf_st_rts_is_jittable_and_differentiable() -> None:
    """The smoother traces under ``jax.jit`` and has a finite gradient in ``sigma_q``."""
    case = _ekf_st_case(fused=True, masked=True)
    sigma_q = case.pop("sigma_q")

    @jax.jit
    def total(sq: jnp.ndarray) -> jnp.ndarray:
        at_smooth, Pt_smooth = kalman_rts_smoother_1d_ekf_st(**case, sigma_q=sq)
        return jnp.sum(at_smooth) + jnp.sum(Pt_smooth)

    eager = kalman_rts_smoother_1d_ekf_st(**case, sigma_q=sigma_q)
    np.testing.assert_allclose(total(sigma_q), jnp.sum(eager[0]) + jnp.sum(eager[1]), rtol=1e-12)
    assert bool(jnp.all(jnp.isfinite(jax.grad(total)(sigma_q))))
