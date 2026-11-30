from __future__ import annotations

import logging

import jax.numpy as jnp
from jax import lax

logger = logging.getLogger("bunobee")


def kalman_filter_1d_ekf_st(
    a0: jnp.ndarray,
    P0: jnp.ndarray,
    Z: jnp.ndarray,
    sigma_h: jnp.ndarray | float,
    sigma_q: jnp.ndarray | float,
    y: jnp.ndarray,
    logp: bool = False,
    exponent: float = 0.5,
    positivity: jnp.ndarray | None = None,
    a_obs: jnp.ndarray | None = None,
    P_obs: jnp.ndarray | None = None,
    mask: jnp.ndarray | None = None,
) -> tuple[float, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Multi-series EKF with shared latent state, full covariance, and log-state reparameterization.

    Overview
    --------
    Combines the nonlinear EKF mapping from ``kalman_filter_1d_ekf`` with the multi-series
    shared-state full-covariance structure of ``kalman_filter_1d_st``::

        State evolution:    a_t = a_{t-1} + η_t,                              η_t ~ N(0, diag(σ_q²))
        Observation model:  y_{t,j} = Σ_i Z_{t,j,i} · h(a_{t,i}) + ε_{t,j},  ε_{t,j} ~ N(0, σ_{h,j}²)

    where ``h(a_i) = exp(exponent · a_i)`` for nonlinear states and ``h(a_i) = a_i`` for linear.

    Each timestep runs four stages:

    1. **Predict** — propagate state forward, absorbing process noise::

           a_pred = a_{t-1}
           P_pred = P_{t-1} + diag(σ_q²)

    2. **State fusion** (optional) — precision-weighted merge of the predicted state with
       externally disclosed a-space observations (full-covariance form)::

           P_pred ← (P_pred⁻¹ + diag(1/Pt_obs))⁻¹
           a_pred ← P_pred · (P_pred_old⁻¹ · a_pred + at_obs / Pt_obs)

       Steps where ``P_obs = inf`` are no-ops.

    3. **Linearise** — compute per-state effective values and Jacobians around a_pred::

           exp_a    = exp(exponent · a_pred)
           a_eff    = exp_a          for nonlinear states,  a_pred    for linear
           jac_diag = exponent·exp_a for nonlinear states,  1         for linear
           H_t      = Z_t * jac_diag                        (n_series, n_states)
           ŷ_t      = Z_t @ a_eff                           (n_series,)

    4. **Update** — Kalman correction using the linearised Jacobian H_t::

           v_t = y_t − ŷ_t
           F_t = H_t P_pred H_tᵀ + diag(σ_h²)
           K_t = P_pred H_tᵀ F_t⁻¹
           a_t = a_pred + K_t v_t
           P_t = P_pred − K_t H_t P_pred    (symmetrized)

    Missing observations
    --------------------
    Passing ``mask`` turns stage 4 into a **predict-only** step wherever an entry is
    missing. Row j of Z_t is zeroed for a missing series, so ``v_{t,j} = 0``,
    column j of K_t is zero, and the missing series contributes nothing to either
    ``a_t`` or ``P_t``. When a whole row is missing the step reduces exactly to the
    pure prediction ``a_t = a_pred``, ``P_t = P_pred``, which is what lets a NaN
    padded ``y`` carry the state through interior gaps or past the end of the
    sample. The log-likelihood counts only the observed entries. Latent-state fusion
    (stage 2) is a state-space constraint rather than an observation, so it still
    applies on a fully masked step.

    Parameters
    ----------
    a0 : jnp.ndarray, shape (n_states,)
        Initial state mean. For nonlinear states this is in log-intensity space;
        set ``a0[i] = log(v) / exponent`` to start state i at intensity v.
    P0 : jnp.ndarray, shape (n_states, n_states)
        Initial state covariance matrix (full, not diagonal).
    Z : jnp.ndarray, shape (n_steps, n_series, n_states)
        Per-series design matrix. ``Z[t, j]`` is the loading vector for series j at time t.
    sigma_h : float or jnp.ndarray, shape (n_series,)
        Observation noise standard deviation, one per series.
    sigma_q : float or jnp.ndarray, shape () or (n_states,)
        Process noise standard deviation. Broadcast to (n_states,) if scalar.
    y : jnp.ndarray, shape (n_steps, n_series)
        Observed time series, one column per series.
    logp : bool, optional
        Accumulate the approximate multivariate Gaussian log-likelihood. Default False.
    exponent : float, optional
        Exponent in the nonlinear mapping ``exp(exponent · a_t)``. Default 0.5.
    positivity : jnp.ndarray | None, optional, shape (n_states,)
        Boolean mask — True selects states that use the nonlinear exp mapping.
        ``None`` (default) applies the nonlinear mapping to all states.
        Pass ``jnp.zeros(n_states, dtype=bool)`` to recover the linear ``kalman_filter_1d_st``.
    a_obs : jnp.ndarray | None, optional, shape (n_steps, n_states)
        Externally disclosed latent state means in a-space (before the exp transformation).
        Set rows to zero and pair with ``P_obs=inf`` at timesteps with no disclosure.
    P_obs : jnp.ndarray | None, optional, shape (n_steps, n_states)
        Externally disclosed latent state variances in a-space. Use ``jnp.inf`` for
        timesteps / states with no external information.
    mask : jnp.ndarray | None, optional, shape (n_steps, n_series)
        Boolean observation mask — ``True`` marks an observed entry of ``y``, ``False``
        a missing one. ``None`` (default) disables masking entirely and leaves every
        computation, ``log_p`` included, bitwise identical to the unmasked filter; a
        NaN in ``y`` then propagates into the state as before. Pass
        ``~jnp.isnan(y)`` to make NaN entries predict-only. Masked entries of ``y``
        are never read, so they may hold NaN, and rows that are entirely masked out
        need no meaningful ``Z`` either.

    Returns
    -------
    log_p : float
        Accumulated approximate Gaussian log-likelihood over the observed entries
        only. Returns 0.0 when ``logp=False``.
    at : jnp.ndarray, shape (n_steps, n_states)
        Filtered state estimates in a-space.
    Pt : jnp.ndarray, shape (n_steps, n_states, n_states)
        Filtered state covariance matrices.
    vt : jnp.ndarray, shape (n_steps, n_series)
        Innovation (observation residual) per series at each timestep. Zero where
        ``mask`` marks an entry missing.
    Ft : jnp.ndarray, shape (n_steps, n_series, n_series)
        Full innovation covariance matrix at each timestep. A masked-out series
        keeps only its own ``sigma_h**2`` on the diagonal.
    Kt : jnp.ndarray, shape (n_steps, n_states, n_series)
        Kalman gain matrix at each timestep. Zero in the columns of masked-out series.
    """
    logger.debug(
        "kalman_filter_1d_ekf_st inputs — a0: %s, P0: %s, Z: %s, y: %s, sigma_h: %s, sigma_q: %s",
        a0.shape,
        P0.shape,
        Z.shape,
        y.shape,
        getattr(sigma_h, "shape", sigma_h),
        getattr(sigma_q, "shape", sigma_q),
    )

    n_states = a0.shape[0]
    n_series = y.shape[1]
    sigma_h_sq = jnp.broadcast_to(jnp.square(sigma_h), (n_series,))
    sigma_q_sq = jnp.broadcast_to(jnp.square(sigma_q), (n_states,))

    # None → all states use the nonlinear exp mapping
    _positivity = positivity if positivity is not None else jnp.ones(n_states, dtype=bool)

    # default: loc=0, var=inf → zero precision → fusion is a no-op at undisclosed steps
    _has_obs_fusion = a_obs is not None or P_obs is not None
    _at_obs = a_obs if a_obs is not None else jnp.zeros((y.shape[0], n_states))
    _Pt_obs = P_obs if P_obs is not None else jnp.full((y.shape[0], n_states), jnp.inf)

    # None → no masking at all; the traced computation stays bitwise identical.
    _has_mask = mask is not None
    _mask = jnp.asarray(mask, dtype=bool) if mask is not None else jnp.ones(y.shape, dtype=bool)

    def _ekf_st_step(
        carry: tuple[jnp.ndarray, jnp.ndarray, float],
        xs: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[tuple, tuple]:
        """Single EKF step: predict, fuse latent obs, linearise, update."""
        at, Pt, log_p = carry
        yt, Zt, at_obs, Pt_obs, obs_mask = xs

        # ------ Missing observations: zero out Z rows so masked series never update ------
        # A zeroed row j gives yhat_j = 0 and (with yt_j → 0) vt_j = 0, Ht[j] = 0, so
        # Kt[:, j] = 0 and series j contributes nothing to at_new / Pt_new.
        if _has_mask:
            yt = jnp.where(obs_mask, yt, 0.0)
            Zt = jnp.where(obs_mask[:, None], Zt, 0.0)

        # ------ Predict: absorb process noise before fusion and linearisation ------
        a_pred = at
        P_pred = Pt + jnp.diag(sigma_q_sq)
        P_pred = 0.5 * (P_pred + P_pred.T)

        # ------ State fusion in a-space (full-covariance form) ------
        # Bayesian precision-weighted fusion: when Pt_obs = inf → prec_obs = 0 → no-op.
        if _has_obs_fusion:
            # (n_states,)
            prec_obs_diag = 1.0 / Pt_obs
            Pt_inv = jnp.linalg.solve(P_pred, jnp.eye(n_states))
            P_fused_inv = Pt_inv + jnp.diag(prec_obs_diag)
            P_pred = jnp.linalg.solve(P_fused_inv, jnp.eye(n_states))
            P_pred = 0.5 * (P_pred + P_pred.T)
            a_pred = P_pred @ (Pt_inv @ a_pred + prec_obs_diag * at_obs)

        # ------ Linearise around a_pred ------
        # exp(exponent·a_pred); clip to avoid overflow
        # (n_states,)
        exp_a = jnp.exp(jnp.clip(exponent * a_pred, -10.0, 10.0))

        # Per-state effective observation value: exp mapping or identity
        # (n_states,)
        a_eff = jnp.where(_positivity, exp_a, a_pred)

        # Per-state Jacobian scalar: d h(a_i)/d a_i
        # (n_states,)
        jac_diag = jnp.where(_positivity, exponent * exp_a, 1.0)

        # Linearised measurement matrix: H[j, i] = Z[j, i] * jac_diag[i]
        # (n_series, n_states)
        Ht = Zt * jac_diag

        # Predicted observations and innovations
        # (n_series,)
        yhat = Zt @ a_eff
        # (n_series,)
        vt = yt - yhat

        # ------ Update ------
        # Innovation covariance using linearised H (full matrix)
        # (n_series, n_series)
        Ft = Ht @ P_pred @ Ht.T + jnp.diag(sigma_h_sq)

        # Kalman gain via solve to avoid explicit inversion: K = P H.T F⁻¹
        # (n_states, n_series)
        Kt = jnp.linalg.solve(Ft, Ht @ P_pred).T

        # Approximate multivariate Gaussian log-likelihood (Laplace approximation)
        if logp:
            _, log_det_F = jnp.linalg.slogdet(Ft)
            mahal = vt @ jnp.linalg.solve(Ft, vt)
            if _has_mask:
                # Masked series sit alone on the diagonal of Ft with variance sigma_h**2
                # and contribute vt = 0; drop their log-determinant and dimension count
                # so log_p scores the observed entries only.
                n_obs = jnp.sum(obs_mask)
                log_det_F = log_det_F - jnp.sum(jnp.where(obs_mask, 0.0, jnp.log(sigma_h_sq)))
                log_p = log_p - 0.5 * (n_obs * jnp.log(2.0 * jnp.pi) + log_det_F + mahal)
            else:
                log_p = log_p - 0.5 * (n_series * jnp.log(2.0 * jnp.pi) + log_det_F + mahal)

        at_new = a_pred + Kt @ vt
        Pt_new = P_pred - Kt @ Ht @ P_pred
        Pt_new = 0.5 * (Pt_new + Pt_new.T)

        return (at_new, Pt_new, log_p), (at_new, Pt_new, vt, Ft, Kt)

    (_, _, log_p), (at, Pt, vt, Ft, Kt) = lax.scan(
        _ekf_st_step,
        (a0, P0, 0.0),
        (y, Z, _at_obs, _Pt_obs, _mask),
        length=y.shape[0],
    )
    return log_p, at, Pt, vt, Ft, Kt


def kalman_rts_smoother_1d_ekf_st(
    a0: jnp.ndarray,
    P0: jnp.ndarray,
    Z: jnp.ndarray,
    sigma_h: jnp.ndarray | float,
    sigma_q: jnp.ndarray | float,
    y: jnp.ndarray,
    exponent: float = 0.5,
    positivity: jnp.ndarray | None = None,
    a_obs: jnp.ndarray | None = None,
    P_obs: jnp.ndarray | None = None,
    mask: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Extended Rauch-Tung-Striebel smoother for the model of :func:`kalman_filter_1d_ekf_st`.

    Takes the filter's own arguments, runs it for the filtered moments ``a_{t|t}``, ``P_{t|t}`` (its ``at``,
    ``Pt``), then walks back over the filter's linearisation. The states are random walks, so the transition
    Jacobian is the identity and the one-step-ahead prediction is ``a_{t+1|t} = a_{t|t}``,
    ``P_{t+1|t} = P_{t|t} + diag(σ_q²)``, taken before the next step's latent-state fusion::

        J_t     = P_{t|t} P_{t+1|t}⁻¹
        a_{t|n} = a_{t|t} + J_t (a_{t+1|n} − a_{t+1|t})
        P_{t|n} = P_{t|t} + J_t (P_{t+1|n} − P_{t+1|t}) J_tᵀ    (symmetrized)

    from ``a_{n-1|n} = a_{n-1|n-1}``. The nonlinear observation enters only through the filtered moments, which
    already carry its linearisation around each ``a_pred``, so the backward pass needs no Jacobian of its own.

    The smoothed moments are exact when no state is flagged in ``positivity``: the model is then linear-Gaussian
    and the smoother equals :func:`kalman_rts_smoother_1d_st` run with ``P0 + diag(σ_q²)``, the filter adding the
    process noise before step 0. With nonlinear states they are the usual extended-smoother approximation.
    Latent-state fusion (``a_obs``, ``P_obs``) and the observation ``mask`` act at their own step, as in the
    filter. The smoother is traceable and differentiable in every array argument.

    Parameters
    ----------
    a0, P0, Z, sigma_h, sigma_q, y, exponent, positivity, a_obs, P_obs, mask
        As in :func:`kalman_filter_1d_ekf_st`.

    Returns
    -------
    at_smooth : jnp.ndarray, shape (n_steps, n_states)
        Smoothed state means ``E[a_t | y_{0:n-1}]`` in a-space.
    Pt_smooth : jnp.ndarray, shape (n_steps, n_states, n_states)
        Smoothed state covariances ``Cov[a_t | y_{0:n-1}]``.
    """
    logger.debug(
        "kalman_rts_smoother_1d_ekf_st inputs — a0: %s, P0: %s, Z: %s, y: %s",
        a0.shape,
        P0.shape,
        Z.shape,
        y.shape,
    )
    _, a_filt, P_filt, _, _, _ = kalman_filter_1d_ekf_st(
        a0=a0,
        P0=P0,
        Z=Z,
        sigma_h=sigma_h,
        sigma_q=sigma_q,
        y=y,
        logp=False,
        exponent=exponent,
        positivity=positivity,
        a_obs=a_obs,
        P_obs=P_obs,
        mask=mask,
    )
    sigma_q_diag = jnp.diag(jnp.broadcast_to(jnp.square(sigma_q), (a0.shape[0],)))

    def _step(
        carry: tuple[jnp.ndarray, jnp.ndarray],
        xs: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]:
        """Single backward RTS step from t+1 to t."""
        a_smooth_next, P_smooth_next = carry
        # (n_states,), (n_states, n_states)
        a_f, P_f = xs
        # Identity transition: a_{t+1|t} = a_{t|t}, P_{t+1|t} = P_{t|t} + diag(σ_q²)
        P_p = P_f + sigma_q_diag
        P_p = 0.5 * (P_p + P_p.T)
        # J = P_f P_p⁻¹ → Jᵀ = P_p⁻¹ P_f (both covariances symmetric)
        J = jnp.linalg.solve(P_p, P_f).T
        a_smooth = a_f + J @ (a_smooth_next - a_f)
        P_smooth = P_f + J @ (P_smooth_next - P_p) @ J.T
        P_smooth = 0.5 * (P_smooth + P_smooth.T)
        return (a_smooth, P_smooth), (a_smooth, P_smooth)

    # The last step has no successor, so its smoothed moments are the filtered ones.
    _, (a_head, P_head) = lax.scan(
        _step,
        (a_filt[-1], P_filt[-1]),
        (a_filt[:-1], P_filt[:-1]),
        reverse=True,
    )
    at_smooth = jnp.concatenate([a_head, a_filt[-1:]], axis=0)
    Pt_smooth = jnp.concatenate([P_head, P_filt[-1:]], axis=0)
    return at_smooth, Pt_smooth
