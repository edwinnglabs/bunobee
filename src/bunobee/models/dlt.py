import logging
import operator
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax import lax
import jax
import pandas as pd
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median
import xarray as xr
from typing import Any, Callable, Dict, List, Optional

from ..utils import flatten_front_dim
from ..regression import RegressionScheme
from .base import Forecaster
from .inference import MAP, SVI, Inference
from .inference import NUTS as NUTSInference
from .obs import Normal, ObsFamily, RealObsFamily, StudentT

logger = logging.getLogger("bunobee")

NOISE_DISTS = ("normal", "student_t")


def obs_from_noise_dist(noise_dist: str = "normal", min_nu: float = 5.0, max_nu: float = 40.0) -> RealObsFamily:
    """The observation family a ``noise_dist`` name stands for: ``Normal()`` or ``StudentT(min_nu, max_nu)``.

    Raises
    ------
    ValueError
        If ``noise_dist`` is not one of ``"normal"`` / ``"student_t"``, or if it is ``"student_t"`` and not
        ``0 < min_nu < max_nu``.
    """
    if noise_dist not in NOISE_DISTS:
        raise ValueError(f"noise_dist must be one of {NOISE_DISTS}, got {noise_dist!r}")
    return StudentT(min_nu=min_nu, max_nu=max_nu) if noise_dist == "student_t" else Normal()


def _obs_in_idata(idata: xr.Dataset) -> RealObsFamily:
    """The family of a ``run_dlt_model`` posterior fitted by ``noise_dist``: ``StudentT`` when it holds ``nu``.

    Only the parameters stored in ``idata`` are used to draw noise, so the priors of the family returned do not matter.
    """
    return StudentT() if "nu" in idata else Normal()


def dlt_transition_step(carry, inputs, lev_sm: float, slp_sm: float, theta: float):
    """Single transition step for the Damped Local Trend (DLT) model, compatible with `lax.scan`.

    Computes the one-step-ahead forecast (`dlt_comp_t = lev_prev + theta * slp_prev`),
    then updates the level and slope via exponential smoothing. NaN observations are
    skipped — the state is carried forward unchanged.

    Args
    ----
    carry: Tuple ``(lev_prev, slp_prev)`` — the level and slope from the previous step.
    inputs: Tuple ``(y_t, eps_t)`` where ``y_t`` is the observation (use ``jnp.nan``
        for out-of-sample steps) and ``eps_t`` is a noise draw.  When ``y_t`` is NaN
        the forecast ``dlt_comp_t + eps_t`` is substituted as the pseudo-observation
        so that the level and slope evolve stochastically out-of-sample.
    lev_sm: Level smoothing factor in ``[0, 1]``.
    slp_sm: Slope smoothing factor in ``[0, 1]``.
    theta: Damping factor applied to the slope each step.

    Returns
    -------
    carry: Updated ``(new_lev, new_slp)`` tuple for the next step.
    outputs: Tuple ``(new_lev, new_slp, dlt_comp_t)`` stacked by ``lax.scan``.

    Examples
    --------
    >>> from jax import lax
    >>> from bunobee.models.dlt import dlt_transition_step
    >>> _, (levs, slps, dlt_comp) = lax.scan(
    ...     lambda carry, y_t: dlt_transition_step(carry, y_t, lev_sm, slp_sm, theta),
    ...     (y[0], 0.0), y
    ... )
    """
    lev_prev, slp_prev = carry

    # forecast
    dlt_comp_t = lev_prev + theta * slp_prev

    y_t, eps_t = inputs

    y_t = jnp.where(jnp.isnan(y_t), dlt_comp_t + eps_t, y_t)

    new_lev = jnp.where(
        jnp.isfinite(y_t),
        lev_sm * y_t + (1 - lev_sm) * (dlt_comp_t),
        lev_prev,
    )
    new_slp = jnp.where(
        jnp.isfinite(y_t),
        slp_sm * (new_lev - lev_prev) + (1 - slp_sm) * slp_prev,
        slp_prev,
    )

    return (new_lev, new_slp), (new_lev, new_slp, dlt_comp_t)


def dlt_model(
    lev_sm: float,
    slp_sm: float,
    theta: float,
    y: jnp.ndarray,
    reg_input: Optional[Dict[str, Any]] = None,
    pos_coef_sum_scale: Optional[float] = None,
    noise_dist: str = "normal",
    min_nu: float = 5.0,
    max_nu: float = 40.0,
    obs: Optional[ObsFamily] = None,
):
    """NumPyro probabilistic model for Damped Local Trend (DLT) time series.

    Samples the family's parameters (``sigma`` from a ``HalfNormal`` prior, and ``nu`` for
    Student-t), optionally adds a regression component (neutral / negative-constrained /
    positive-constrained coefficients),
    runs the DLT recursion via ``lax.scan``, and registers the likelihood of the observation
    family ``obs``: Normal by default, Student-t with ``noise_dist="student_t"``.

    Deterministic sites registered: ``yhat``, ``dlt_comp``, ``reg_comp``,
    ``last_lev``, ``last_slp``, and ``coef`` (when regression is used).

    Args
    ----
    lev_sm: Level smoothing factor (scalar).
    slp_sm: Slope smoothing factor (scalar).
    theta: Damping factor (scalar).
    y: Observations, shape ``(n_steps,)``. NaN values are masked in the likelihood.
    reg_input: Optional dict keyed by sign (``"="``, ``"+"``, ``"-"``), each mapping
        to a sub-dict with ``"covariates"`` (array), ``"coef_loc"``, and
        ``"coef_scale"`` for the coefficient prior.
    pos_coef_sum_scale: Optional scale of a ``HalfNormal`` constraint on the sum of the
        positive (``"+"``) coefficients, added as a ``pos_coef_sum`` factor on top of
        their own priors. Requires ``"+"`` regressors in ``reg_input``. See
        :func:`run_dlt_model`.
    noise_dist: Observation noise distribution, ``"normal"`` (default) or ``"student_t"``.
        With ``"student_t"`` the degrees of freedom ``nu`` are sampled from
        ``Uniform(min_nu, max_nu)`` and the likelihood is ``StudentT(nu, yhat, sigma)``.
    min_nu: Lower bound of the ``nu`` prior; used only with ``"student_t"``.
    max_nu: Upper bound of the ``nu`` prior; used only with ``"student_t"``.
    obs: Observation family (see :mod:`bunobee.models.obs`), sampled with bare site names
        (``sigma``, ``nu``). Overrides ``noise_dist`` / ``min_nu`` / ``max_nu`` when given.
    """
    y = jnp.asarray(y, dtype=y.dtype)
    if obs is None:
        obs = obs_from_noise_dist(noise_dist, min_nu, max_nu)
    obs_params = obs.sample_params(None)

    if reg_input is not None:
        coefs = []
        neu_reg_comp = neg_reg_comp = pos_reg_comp = jnp.zeros_like(y)
        neu_reg_input = reg_input.get("=", None)
        if neu_reg_input is not None:
            neu_coef_loc_prior = neu_reg_input["coef_loc"]
            neu_coef_scale_prior = neu_reg_input["coef_scale"]
            neu_covariates = neu_reg_input["covariates"]
            neu_coef = numpyro.sample("neu_coef", dist.Normal(loc=neu_coef_loc_prior, scale=neu_coef_scale_prior))
            coefs.append(neu_coef)
            neu_reg_comp = jnp.sum(neu_covariates * neu_coef, axis=-1)
        neg_reg_input = reg_input.get("-", None)
        if neg_reg_input is not None:
            neg_coef_loc_prior = neg_reg_input["coef_loc"]
            neg_coef_scale_prior = neg_reg_input["coef_scale"]
            neg_covariates = neg_reg_input["covariates"]
            neg_coef = numpyro.sample(
                "neg_coef",
                dist.TruncatedNormal(
                    loc=neg_coef_loc_prior,
                    scale=neg_coef_scale_prior,
                    high=0.0,
                ),
            )
            coefs.append(neg_coef)
            neg_reg_comp = jnp.sum(neg_covariates * neg_coef, axis=-1)
        pos_reg_input = reg_input.get("+", None)
        if pos_reg_input is not None:
            pos_coef_loc_prior = pos_reg_input["coef_loc"]
            pos_coef_scale_prior = pos_reg_input["coef_scale"]
            pos_covariates = pos_reg_input["covariates"]
            pos_coef = numpyro.sample(
                "pos_coef",
                dist.TruncatedNormal(
                    loc=pos_coef_loc_prior,
                    scale=pos_coef_scale_prior,
                    low=0.0,
                ),
            )
            coefs.append(pos_coef)
            pos_reg_comp = jnp.sum(pos_covariates * pos_coef, axis=-1)
            if pos_coef_sum_scale is not None:
                # joint prior: own TruncatedNormal per coefficient x HalfNormal on their sum
                numpyro.factor("pos_coef_sum", dist.HalfNormal(pos_coef_sum_scale).log_prob(jnp.sum(pos_coef)))
        # (n_steps, )
        reg_comp = neu_reg_comp + neg_reg_comp + pos_reg_comp
        if coefs:
            coef = jnp.concatenate(coefs, axis=-1)
            numpyro.deterministic("coef", coef)
    else:
        reg_comp = jnp.zeros_like(y)

    # scan with the partial function
    final_states, all_states = lax.scan(
        lambda carry, inputs: dlt_transition_step(carry, inputs, lev_sm, slp_sm, theta),
        (y[0] - reg_comp[0], 0.0),
        (y - reg_comp, jnp.zeros_like(y)),
    )
    _, _, dlt_comp = all_states
    last_lev, last_slp = final_states
    # mid point estimation
    yhat = dlt_comp + reg_comp

    numpyro.deterministic("yhat", yhat)
    # use for in-sample
    numpyro.deterministic("dlt_comp", dlt_comp)
    numpyro.deterministic("reg_comp", reg_comp)
    # use for out-of-sample
    numpyro.deterministic("last_lev", last_lev)
    numpyro.deterministic("last_slp", last_slp)

    # likelihood
    numpyro.sample("observations", obs.dist(yhat, obs_params), obs=y, obs_mask=jnp.isfinite(y))


def run_dlt_model(
    rng_key: jnp.ndarray,
    lev_sm: float,
    slp_sm: float,
    theta: float,
    y: np.ndarray,
    mcmc_run_args: Dict[str, Any],
    regression_scheme: Optional[RegressionScheme] = None,
    covariates_df: Optional[pd.DataFrame] = None,
    pos_coef_sum_scale: Optional[float] = None,
    noise_dist: str = "normal",
    min_nu: float = 5.0,
    max_nu: float = 40.0,
) -> xr.Dataset:
    """Run NUTS/MCMC on the DLT model and return an inference dataset (``idata``) as an ``xr.Dataset``.

    ``noise_dist="student_t"`` swaps the Normal likelihood for a Student-t one, a heavier-tailed backup when
    outliers pull the Normal fit around (as in Orbit's DLT). Its degrees of freedom ``nu`` get a
    ``Uniform(min_nu, max_nu)`` prior and are sampled with the rest of the model; the posterior ``nu`` is kept in
    the returned dataset and :func:`make_inference` then draws Student-t forecast noise.

    A total scale constraint on the positive regressors (e.g. the spend channels of a marketing mix model) is
    applied in the same fit with ``pos_coef_sum_scale``. The joint prior of the positive coefficients becomes

    ``p(coef) ∝ prod_i TruncatedNormal(coef_i; loc_i, scale_i, low=0) * HalfNormal(sum_i coef_i; pos_coef_sum_scale)``

    so the coefficients share one budget for their total size while each keeps its own scheme prior (e.g. a
    lift-test calibrated ``loc_prior`` / ``scale_prior``). How the total splits across regressors is learned from
    the data in the same fit, which replaces a two-stage fit that first fits with default priors and then refits
    with ``scale_prior_i = total_scale * coef_i / sum(coef)``. Set each ``scale_prior`` wide enough not to bind
    (e.g. the first-stage default) and let ``pos_coef_sum_scale`` shrink the sum. The ``loc_prior`` /
    ``scale_prior`` reported by :func:`get_regression_summary` are the per-coefficient factors only, not the
    joint prior.

    Args
    ----
    rng_key: JAX random key for reproducibility.
    lev_sm: Level smoothing factor.
    slp_sm: Slope smoothing factor.
    theta: Damping factor.
    y: Observations, shape ``(n_steps,)``.
    mcmc_run_args: Keyword arguments forwarded to ``numpyro.infer.MCMC`` (e.g.
        ``num_warmup``, ``num_samples``, ``num_chains``).
    regression_scheme: Optional ``RegressionScheme`` defining regressor signs and
        coefficient priors.
    covariates_df: Optional DataFrame of covariates, shape ``(n_steps, n_var)``.
        Required when ``regression_scheme`` is provided.
    pos_coef_sum_scale: Optional scale (``> 0``) of a ``HalfNormal`` constraint on the sum of the
        positive (``"+"``) coefficients. Default ``None`` leaves the model unchanged.
    noise_dist: Observation noise distribution, ``"normal"`` (default) or ``"student_t"``.
    min_nu: Lower bound (``> 0``) of the uniform prior on the Student-t degrees of freedom ``nu``. Default 5.
        Used only with ``"student_t"``.
    max_nu: Upper bound (``> min_nu``) of the uniform prior on ``nu``. Default 40. Used only with ``"student_t"``.

    Returns
    -------
    xr.Dataset with dimensions ``(chain, draw, time)`` containing:
        ``dlt_comp``, ``dlt_comp_p50``, ``yhat``, ``yhat_p50``, ``resid``,
        ``resid_p50``, ``reg_comp``, ``sigma``, ``last_lev``, ``last_slp``,
        (if regression) ``coef``, ``coef_p50``, ``reg_comp_p50``, and
        (if ``noise_dist="student_t"``) ``nu``.

    Raises
    ------
    ValueError
        If ``pos_coef_sum_scale`` is not positive, or is given without any ``"+"`` regressor; if ``noise_dist`` is
        not one of ``"normal"`` / ``"student_t"``; or if ``noise_dist="student_t"`` and not ``0 < min_nu < max_nu``.
    """
    obs = obs_from_noise_dist(noise_dist, min_nu, max_nu)

    reg_input, var_name = _dlt_reg_input(regression_scheme, covariates_df)
    _check_pos_coef_sum_scale(pos_coef_sum_scale, reg_input)

    init_strategy = init_to_median(num_samples=10)
    kernel = NUTS(dlt_model, init_strategy=init_strategy)
    mcmc = MCMC(kernel, **mcmc_run_args)

    mcmc.run(
        rng_key,
        lev_sm=lev_sm,
        slp_sm=slp_sm,
        theta=theta,
        y=y,
        reg_input=reg_input,
        pos_coef_sum_scale=pos_coef_sum_scale,
        obs=obs,
    )

    posterior_dict = mcmc.get_samples(group_by_chain=True)
    return _dlt_idata(posterior_dict, y, obs, regression_scheme, covariates_df, var_name)


def _dlt_reg_input(
    regression_scheme: Optional[RegressionScheme], covariates_df: Optional[pd.DataFrame]
) -> tuple[Dict[str, Any], List[str]]:
    """Split the regressors by sign into the ``reg_input`` of :func:`dlt_model`.

    Returns ``(reg_input, var_name)``: ``reg_input`` maps each sign present (``"="``, ``"+"``, ``"-"``) to its
    ``coef_loc``, ``coef_scale`` and ``covariates``, and ``var_name`` lists the regressors in that order. Both are
    empty unless ``regression_scheme`` and ``covariates_df`` are both given.
    """
    reg_input: Dict[str, Any] = {}
    var_name: List[str] = []
    if regression_scheme is not None and covariates_df is not None:
        # extract regressors matrix, coef loc and scale
        # separate three groups of regressors with the sign: "=", "+", "-"
        for sign in ["=", "+", "-"]:
            regressors = regression_scheme.scheme.loc[regression_scheme.scheme["sign"] == sign, :].index.to_list()
            if len(regressors) > 0:
                coef_loc = regression_scheme.scheme.loc[regressors, "loc_prior"].values
                coef_loc = jnp.asarray(coef_loc, dtype=jnp.float32)
                coef_scale = regression_scheme.scheme.loc[regressors, "scale_prior"].values
                coef_scale = jnp.asarray(coef_scale, dtype=jnp.float32)
                covariates = covariates_df.loc[:, regressors].values if len(regressors) > 0 else None
                reg_input[sign] = {
                    "coef_loc": coef_loc,
                    "coef_scale": coef_scale,
                    "covariates": covariates,
                }
                var_name += regressors

                logger.debug(f"sign: {sign}")
                logger.debug(f"regressors: {regressors}")
                logger.debug(f"covariates shape: {covariates.shape}")
                logger.debug(f"coef_loc: {coef_loc}")
                logger.debug(f"coef_scale: {coef_scale}")
    return reg_input, var_name


def _check_pos_coef_sum_scale(pos_coef_sum_scale: Optional[float], reg_input: Dict[str, Any]) -> None:
    """Raise unless ``pos_coef_sum_scale`` is ``None``, or positive with at least one ``"+"`` regressor."""
    if pos_coef_sum_scale is not None:
        if not pos_coef_sum_scale > 0:
            raise ValueError(f"pos_coef_sum_scale must be positive, got {pos_coef_sum_scale}")
        if "+" not in reg_input:
            raise ValueError("pos_coef_sum_scale needs at least one '+' regressor in regression_scheme")


def _dlt_idata(
    posterior_dict: Dict[str, Any],
    y: np.ndarray,
    obs: ObsFamily,
    regression_scheme: Optional[RegressionScheme],
    covariates_df: Optional[pd.DataFrame],
    var_name: List[str],
) -> xr.Dataset:
    """Package the chain-grouped samples of :func:`dlt_model` as the ``idata`` :func:`run_dlt_model` returns.

    Each parameter of ``obs`` (``sigma``, and ``nu`` for Student-t) is kept with dims ``(chain, draw)``.
    """
    # transform them into xr.Dataset
    n_chains, n_draws, n_steps = posterior_dict["dlt_comp"].shape

    dlt_comp_p50 = jnp.median(posterior_dict["dlt_comp"], axis=(0, 1))

    data_vars = {
        "dlt_comp": (["chain", "draw", "time"], posterior_dict["dlt_comp"]),
        "dlt_comp_p50": (["time"], dlt_comp_p50),  # median of in-sample forecast
        # in-sample prediction before reverse transform with original covariates
        "yhat": (["chain", "draw", "time"], posterior_dict["yhat"]),
        "resid": (["chain", "draw", "time"], y - posterior_dict["yhat"]),
        "reg_comp": (["chain", "draw", "time"], posterior_dict["reg_comp"]),
        **{param: (["chain", "draw"], posterior_dict[param]) for param in obs.param_names},
        "last_lev": (["chain", "draw"], posterior_dict["last_lev"]),
        "last_slp": (["chain", "draw"], posterior_dict["last_slp"]),
    }
    coords = {
        "draw": np.arange(n_draws),
        "chain": np.arange(n_chains),
        "time": np.arange(n_steps),
    }

    if regression_scheme is not None:
        # add seasonal regressor coefficient samples
        coef_p50 = jnp.median(posterior_dict["coef"], axis=(0, 1))
        # (n_steps, )
        reg_comp_p50 = np.sum(coef_p50 * covariates_df[var_name].values, axis=-1)
        # (n_steps, )
        yhat_p50 = dlt_comp_p50 + reg_comp_p50
        data_vars.update(
            {
                "coef": (["chain", "draw", "var_name"], posterior_dict["coef"]),
                "coef_p50": (["var_name"], coef_p50),
                "reg_comp_p50": (["time"], reg_comp_p50),
                "yhat_p50": (["time"], yhat_p50),
            }
        )
        coords.update(
            {
                "var_name": var_name,
            }
        )
    else:
        # (n_steps, )
        yhat_p50 = dlt_comp_p50
        data_vars.update(
            {
                "yhat_p50": (["time"], yhat_p50),
            }
        )

    data_vars.update(
        {
            "resid_p50": (["time"], y - yhat_p50),
        }
    )

    idata = xr.Dataset(data_vars=data_vars, coords=coords)

    return idata


def get_coef_sign_fraction(idata: xr.Dataset) -> pd.DataFrame:
    """Fraction of posterior coefficient samples above and below zero, per regressor.

    Parameters
    ----------
    idata : xr.Dataset
        Inference dataset from :func:`run_dlt_model` fitted with a regression scheme, i.e. holding ``coef``
        with dimensions ``(chain, draw, var_name)``.

    Returns
    -------
    pd.DataFrame
        Indexed by ``regressor`` (in ``var_name`` order) with columns ``frac_pos`` (fraction of samples ``> 0``)
        and ``frac_neg`` (fraction ``< 0``). Samples exactly at zero count toward neither, so the two may sum
        to less than one.

    Raises
    ------
    ValueError
        If ``idata`` has no ``coef`` variable (the model was fitted without regressors).
    """
    if "coef" not in idata:
        raise ValueError("idata has no 'coef' variable; fit run_dlt_model with a regression scheme")
    # (n_samples, n_var)
    coef = flatten_front_dim(idata["coef"].to_numpy(), n=2)
    return pd.DataFrame(
        {
            "frac_pos": np.mean(coef > 0, axis=0),
            "frac_neg": np.mean(coef < 0, axis=0),
        },
        index=pd.Index(idata["var_name"].to_numpy(), name="regressor"),
    )


def get_regression_summary(
    idata: xr.Dataset,
    regression_scheme: Optional[RegressionScheme] = None,
    lower: float = 0.05,
    upper: float = 0.95,
) -> pd.DataFrame:
    """Summarise posterior regression coefficients, one row per regressor.

    Parameters
    ----------
    idata : xr.Dataset
        Inference dataset from :func:`run_dlt_model` fitted with a regression scheme.
    regression_scheme : RegressionScheme, optional
        The scheme used for the fit. When given, its ``sign``, ``loc_prior`` and ``scale_prior`` columns are
        joined onto the summary by regressor.
    lower, upper : float
        Quantiles in ``[0, 1]`` for the credible interval. Default 0.05 and 0.95.

    Returns
    -------
    pd.DataFrame
        Indexed by ``regressor`` (in ``var_name`` order) with columns ``coef_p50``, ``coef_p<lower>``,
        ``coef_p<upper>`` (quantile as a percentage, e.g. ``coef_p05`` and ``coef_p95``), ``frac_pos`` and
        ``frac_neg`` (see :func:`get_coef_sign_fraction`), then ``sign``, ``loc_prior`` and ``scale_prior``
        when ``regression_scheme`` is given.

    Raises
    ------
    ValueError
        If ``idata`` has no ``coef`` variable, or ``lower`` / ``upper`` are not ordered quantiles in ``[0, 1]``.
    """
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError(f"need 0 <= lower < upper <= 1, got lower={lower}, upper={upper}")
    sign_fraction = get_coef_sign_fraction(idata)
    # (n_samples, n_var)
    coef = flatten_front_dim(idata["coef"].to_numpy(), n=2)
    quantiles = np.quantile(coef, [0.5, lower, upper], axis=0)
    summary = pd.DataFrame(
        {
            "coef_p50": quantiles[0],
            f"coef_p{lower * 100:02g}": quantiles[1],
            f"coef_p{upper * 100:02g}": quantiles[2],
        },
        index=sign_fraction.index,
    ).join(sign_fraction)
    if regression_scheme is not None:
        # priors are object dtype when the scheme was built from an empty frame
        scheme = regression_scheme.get_scheme()[["sign", "loc_prior", "scale_prior"]].astype(
            {"loc_prior": float, "scale_prior": float}
        )
        summary = summary.join(scheme)
    return summary


def generate_dlt_components(
    rng_key: jnp.ndarray,
    idata: xr.Dataset,
    end_step: int,
    lev_sm: float,
    slp_sm: float,
    theta: float,
    oos_y: Optional[jnp.ndarray] = None,
    obs: Optional[RealObsFamily] = None,
) -> jnp.ndarray:
    """Generate DLT component samples for in-sample and (optionally) out-of-sample steps.

    For steps already covered by the fitted model (``step < n_train_steps``), the
    in-sample ``dlt_comp`` draws are returned directly.  For additional steps
    (``end_step > n_train_steps``), the DLT recursion is continued from the last
    posterior level/slope, with noise sampled from the ``sigma`` posterior driving
    stochastic state evolution.

    Note: the returned ``dlt_comp`` values are the *deterministic* one-step-ahead
    forecasts (``lev + theta * slp``).  Noise only affects the level/slope trajectory
    for subsequent steps, not the component values themselves.

    Args
    ----
    rng_key: JAX random key used to draw noise for out-of-sample steps.
    idata: ``xr.Dataset`` returned by ``run_dlt_model``, must contain
        ``dlt_comp``, ``sigma``, ``last_lev``, and ``last_slp``.
    end_step: Total number of time steps to generate (in-sample + out-of-sample).
    lev_sm: Level smoothing factor.
    slp_sm: Slope smoothing factor.
    theta: Damping factor.
    oos_y: Optional observed values for out-of-sample steps, shape
        ``(n_oos_steps,)`` or ``(n_oos_steps, n_samples)``.  When provided,
        actual observations replace the NaN pseudo-observations so the state
        updates are conditioned on them (useful for out-of-sample evaluation).  Defaults to
        all-NaN, meaning fully generative OOS simulation.
    obs: Observation family of the fit, which draws the state noise; see
        :func:`generate_noise_components`.

    Returns
    -------
    jnp.ndarray of shape ``(n_samples, end_step)`` containing the DLT component
    draws across all requested time steps.
    """
    if idata.get("dlt_comp") is None:
        raise ValueError("idata must contain 'dlt_comp' variable.")
    else:
        # in-sample forecast
        # (n_samples, n__train_steps)
        dlt_comp_is_samples = flatten_front_dim(idata["dlt_comp"].to_numpy(), n=2)
        n_samples, n_train_steps = dlt_comp_is_samples.shape
        logger.debug(f"dlt_comp_is_samples shape: {dlt_comp_is_samples.shape}")
        logger.info(f"Collecting in-sample forecasts from step 0 to {n_train_steps}.")

    if end_step > n_train_steps:
        n_oos_steps = end_step - n_train_steps

        # (n_samples, )
        last_lev = flatten_front_dim(idata["last_lev"].to_numpy(), n=2)
        last_slp = flatten_front_dim(idata["last_slp"].to_numpy(), n=2)

        # float64 to make sure it works with both 32 or 64 bit
        last_lev = jnp.asarray(last_lev, dtype=jnp.float64)
        last_slp = jnp.asarray(last_slp, dtype=jnp.float64)

        # log the shapes
        logger.debug(f"last_lev shape: {last_lev.shape}")
        logger.debug(f"last_slp shape: {last_slp.shape}")

        if oos_y is None:
            oos_y = jnp.full((n_oos_steps, n_samples), jnp.nan)

        logger.info(f"Generating out-of-sample forecasts from step {n_train_steps} to {end_step}.")

        oos_steps = end_step - n_train_steps
        # (n_oos_steps, n_samples)
        eps_samples = generate_noise_components(rng_key, idata, oos_steps, obs=obs).transpose()

        # scan with the partial function
        _, all_states = lax.scan(
            lambda carry, inputs: dlt_transition_step(carry, inputs, lev_sm, slp_sm, theta),
            (last_lev, last_slp),
            (oos_y, eps_samples),
        )
        # out-of-sample forecast
        # (n_forecast_steps, n_samples)
        _, _, dlt_comp_oos_samples = all_states

        logger.debug("Concatenating in-sample and out-of-sample forecasts.")
        dlt_comp_oos_samples = jnp.transpose(dlt_comp_oos_samples, axes=(-1, -2))
        dlt_comp_samples = jnp.concatenate((dlt_comp_is_samples, dlt_comp_oos_samples), axis=-1)
    else:
        # logger.debug("No out-of-sample forecast needed.")
        dlt_comp_samples = dlt_comp_is_samples

    logger.debug(f"dlt_comp_samples shape: {dlt_comp_samples.shape}")

    return dlt_comp_samples


def generate_noise_components(
    rng_key: jnp.ndarray,
    idata: xr.Dataset,
    steps: int,
    obs: Optional[RealObsFamily] = None,
) -> jnp.ndarray:
    """Draw observation-noise samples from the posterior parameters of the observation family.

    Args
    ----
    rng_key: JAX random key.
    idata: ``xr.Dataset`` returned by ``run_dlt_model``, must contain
        ``sigma`` with dimensions ``(chain, draw)``, and ``nu`` when fitted
        with ``noise_dist="student_t"``.
    steps: Number of time steps to generate noise for.
    obs: Observation family of the fit, whose ``noise`` draws the samples from the
        parameters stored in ``idata``. By default ``StudentT`` when ``idata`` holds
        ``nu`` and ``Normal`` otherwise, the families ``noise_dist`` fits.

    Returns
    -------
    jnp.ndarray of shape ``(n_samples, steps)`` where each row is an
    independent draw from ``Normal(0, sigma_i)`` for posterior sample ``i``,
    or from ``StudentT(nu_i, 0, sigma_i)`` for Student-t.
    """
    if obs is None:
        obs = _obs_in_idata(idata)
    # (n_samples, 1) per parameter, broadcast over steps
    params = {param: flatten_front_dim(idata[param].to_numpy(), n=2)[:, None] for param in obs.param_names}
    return obs.noise(rng_key, params, (idata.sizes["chain"] * idata.sizes["draw"], steps))


def make_inference(
    rng_key: jnp.ndarray,
    idata: xr.Dataset,
    lev_sm: float,
    slp_sm: float,
    theta: float,
    end_step: Optional[int] = None,
    covariates_df: Optional[pd.DataFrame] = None,
    transform_callback: Optional[Callable] = None,
    noise_embed: bool = False,
    conditional_response: Optional[np.ndarray] = None,
    obs: Optional[RealObsFamily] = None,
) -> xr.Dataset:
    """Generate full forecast samples by combining DLT and regression components.

    Calls ``generate_dlt_comp_samples`` for the trend, adds the regression component
    (when covariates are provided), and optionally applies a back-transform.

    When ``covariates_df`` is supplied and ``"coef"`` is present in ``idata``,
    ``end_step`` is inferred from the length of the covariates and must not be set
    manually.  Without covariates, ``end_step`` is required.

    Args
    ----
    rng_key: JAX random key for reproducibility.
    idata: ``xr.Dataset`` returned by ``run_dlt_model``.
    lev_sm: Level smoothing factor.
    slp_sm: Slope smoothing factor.
    theta: Damping factor.
    end_step: Total steps to forecast. Ignored (overridden) when covariates are given;
        required otherwise.
    covariates_df: Optional DataFrame of covariates, shape ``(n_steps, n_var)``.
        Column names must match the ``var_name`` coordinate in ``idata``.
    transform_callback: Optional callable applied element-wise to ``forecast_samples``
        (e.g. to reverse a log transform).
    noise_embed: If ``True``, adds a draw from ``Normal(0, sigma)`` (``StudentT(nu, 0, sigma)``
        when fitted with ``noise_dist="student_t"``, see :func:`generate_noise_components`) to
        ``forecast_samples`` to represent observation-level uncertainty.  The
        noise is sampled independently from the noise already used inside
        ``generate_dlt_components`` for stochastic state evolution.
        Defaults to ``False`` (return the deterministic trend + regression), in which
        case the band reflects only state-propagated uncertainty (zero at the first
        step) and is narrower than the predictive distribution of ``y``.  Set
        ``True`` for intervals that cover future observations.
    conditional_response: Optional actuals past the train end used to update the latent
        level and slope, shape ``(total_steps,)`` where ``total_steps`` is
        ``len(covariates_df)`` when covariates are given and ``end_step`` otherwise.
        Entries in the train span are ignored.  Beyond the train end, NaN means "make a
        real forecast for this step" and a finite value is used as the observation in
        the state update.  The ``dlt_comp_samples`` at a conditioned step is still the
        one-step-ahead forecast made before seeing that actual; later steps start from
        the updated states.  Regression effects are removed from the actuals per
        posterior sample before the update, consistent with ``dlt_model``.
    obs: Observation family of the fit, which draws the noise; by default the family
        ``noise_dist`` fitted (see :func:`generate_noise_components`).

    Returns
    -------
    xr.Dataset with dimensions ``(sample, time)`` containing:
        ``dlt_comp_samples``, ``eps_samples``, ``forecast_samples``, and
        (if regression) ``reg_comp_samples`` with an additional ``var_name``
        dimension.  ``forecast_samples`` equals
        ``dlt_comp + reg_comp [+ eps]`` depending on ``noise_embed``.
    """
    if "coef" in idata and covariates_df is not None:
        # (n_samples, n_var)
        coef = flatten_front_dim(idata["coef"].to_numpy(), n=2)
        var_names = list(idata["coef"].var_name.values)
        covariates = covariates_df[var_names].values
        logger.debug(f"var_names: {var_names}")
        logger.debug(f"coef shape: {coef.shape}")
        logger.debug(f"covariates shape: {covariates.shape}")
        # Keep individual variable contributions: (n_samples, n_var) * (n_steps, n_var) -> (n_samples, n_steps, n_var)
        # coef[:, None, :] is (n_samples, 1, n_var), covariates[None, :, :] is (1, n_steps, n_var)
        reg_comp_samples_per_var = coef[:, None, :] * covariates[None, :, :]
        logger.debug(f"reg_comp_samples_per_var shape: {reg_comp_samples_per_var.shape}")
        # Sum over variables to get total reg component: (n_samples, n_steps)
        reg_comp_samples_total = np.sum(reg_comp_samples_per_var, axis=-1)
        logger.debug(f"reg_comp_samples_total shape: {reg_comp_samples_total.shape}")
        end_step = reg_comp_samples_total.shape[-1]
        logger.info(f"Overriding end_step to {end_step} based on regression components.")
        has_regression = True
    else:
        if end_step is None:
            raise ValueError("end_step must be provided if covariates are not provided.")
        logger.debug(f"end_step: {end_step}")
        reg_comp_samples_total = 0
        has_regression = False

    oos_y = None
    if conditional_response is not None:
        conditional_response = np.asarray(conditional_response, dtype=float)
        n_train_steps = idata["dlt_comp"].shape[-1]
        if conditional_response.ndim != 1:
            raise ValueError(f"conditional_response must be 1-D, got shape {conditional_response.shape}.")
        if conditional_response.shape[0] != end_step:
            raise ValueError(
                f"conditional_response must have length {end_step} "
                f"({'len(covariates_df)' if has_regression else 'end_step'}), got {conditional_response.shape[0]}."
            )
        if end_step <= n_train_steps:
            raise ValueError(
                f"conditional_response needs steps beyond the train end ({n_train_steps}); total length is {end_step}."
            )
        # (n_oos_steps, n_samples): states are fitted on y - reg_comp, so remove it per posterior sample
        oos_y = (
            conditional_response[n_train_steps:, None]
            - np.broadcast_to(reg_comp_samples_total, (idata["sigma"].size, end_step))[:, n_train_steps:].T
        )

    rng_key = jax.random.split(rng_key, num=1)[0]
    dlt_comp_samples = generate_dlt_components(rng_key, idata, end_step, lev_sm, slp_sm, theta, oos_y=oos_y, obs=obs)
    logger.debug(f"dlt_comp_samples shape: {dlt_comp_samples.shape}")

    rng_key = jax.random.split(rng_key, num=1)[0]
    eps_samples = generate_noise_components(rng_key, idata, end_step, obs=obs)

    forecast_samples = dlt_comp_samples + reg_comp_samples_total
    if noise_embed:
        forecast_samples = forecast_samples + eps_samples
    if transform_callback is not None:
        forecast_samples = transform_callback(forecast_samples)

    logger.debug(f"forecast_samples shape: {forecast_samples.shape}")

    # Build xr.Dataset
    n_samples, n_steps = dlt_comp_samples.shape

    data_vars = {
        "dlt_comp_samples": (["sample", "time"], np.asarray(dlt_comp_samples)),
        "eps_samples": (["sample", "time"], np.asarray(eps_samples)),
        "forecast_samples": (["sample", "time"], np.asarray(forecast_samples)),
    }

    coords = {
        "sample": np.arange(n_samples),
        "time": np.arange(n_steps),
    }

    if has_regression:
        # Add reg_comp_samples with var_name dimension
        data_vars["reg_comp_samples"] = (["sample", "time", "var_name"], reg_comp_samples_per_var)
        coords["var_name"] = var_names

    result = xr.Dataset(data_vars=data_vars, coords=coords)

    return result


def get_forecast_decomposition(
    inference: xr.Dataset,
    groups: Optional[Dict[str, List[str]]] = None,
    lower: float = 0.05,
    upper: float = 0.95,
) -> pd.DataFrame:
    """Decompose a DLT forecast into trend and regression components, summarised per time step.

    Components are additive in model space, so per posterior sample ``yhat = trend + regression`` and
    ``regression`` is the sum of the regressor components. Quantiles are taken per component over samples, so the
    component medians need not add up to the ``yhat`` median.

    Parameters
    ----------
    inference : xr.Dataset
        Output of :func:`make_inference`, holding ``dlt_comp_samples`` and, when fitted with regressors,
        ``reg_comp_samples`` with dimensions ``(sample, time, var_name)``. Use ``end_step`` equal to the train length
        for an in-sample decomposition.
    groups : dict of str to list of str, optional
        Named groups of regressors summed into one component, e.g. ``{"seasonality": ["dow_1", ..., "dow_6"]}``.
        Regressors left out of every group are reported on their own.
    lower, upper : float
        Quantiles in ``[0, 1]`` for the credible interval. Default 0.05 and 0.95.

    Returns
    -------
    pd.DataFrame
        Indexed by ``time`` with columns ``<component>_p50``, ``<component>_p<lower>`` and ``<component>_p<upper>``
        (quantile as a percentage, e.g. ``trend_p05``) for the components ``trend``, then each regressor or group in
        ``var_name`` order of its first regressor, then ``regression``, then ``yhat``. Without regressors only
        ``trend`` and ``yhat`` are reported. ``yhat`` excludes observation noise and any ``transform_callback``, so
        it equals ``forecast_samples`` only when :func:`make_inference` ran with neither.

    Raises
    ------
    ValueError
        If ``lower`` / ``upper`` are not ordered quantiles in ``[0, 1]``, ``groups`` is given without regression
        components, a group names an unknown regressor or shares a regressor with another group, or a component name
        clashes with an ungrouped regressor or a reserved name (``trend``, ``regression``, ``yhat``).
    """
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError(f"need 0 <= lower < upper <= 1, got lower={lower}, upper={upper}")
    groups = groups or {}
    reserved = {"trend", "regression", "yhat"}
    # (n_samples, n_steps)
    trend = np.asarray(inference["dlt_comp_samples"])
    components = {"trend": trend}
    if "reg_comp_samples" in inference:
        var_names = [str(v) for v in inference["var_name"].values]
        grouped = [v for members in groups.values() for v in members]
        unknown = sorted(set(grouped) - set(var_names))
        if unknown:
            raise ValueError(f"groups name unknown regressors: {unknown}")
        shared = sorted({v for v in grouped if grouped.count(v) > 1})
        if shared:
            raise ValueError(f"regressors in more than one group: {shared}")
        ungrouped = set(var_names) - set(grouped)
        clashes = sorted(((set(groups) | ungrouped) & reserved) | (set(groups) & ungrouped))
        if clashes:
            raise ValueError(f"component names clash with an ungrouped regressor or a reserved name: {clashes}")
        component_of = {v: name for name, members in groups.items() for v in members}
        # (n_samples, n_steps, n_var)
        reg_comp = np.asarray(inference["reg_comp_samples"])
        for name in dict.fromkeys(component_of.get(v, v) for v in var_names):
            idx = [i for i, v in enumerate(var_names) if component_of.get(v, v) == name]
            components[name] = reg_comp[..., idx].sum(axis=-1)
        components["regression"] = reg_comp.sum(axis=-1)
        components["yhat"] = trend + components["regression"]
    else:
        if groups:
            raise ValueError("groups given but inference has no 'reg_comp_samples'; fit with a regression scheme")
        components["yhat"] = trend

    columns = {}
    for name, samples in components.items():
        quantiles = np.quantile(samples, [0.5, lower, upper], axis=0)
        columns[f"{name}_p50"] = quantiles[0]
        columns[f"{name}_p{lower * 100:02g}"] = quantiles[1]
        columns[f"{name}_p{upper * 100:02g}"] = quantiles[2]
    return pd.DataFrame(columns, index=pd.Index(inference["time"].to_numpy(), name="time"))


class DLT(Forecaster):
    """Damped Local Trend model behind ``fit`` / ``predict``.

    A thin shell over the functions above: by default :meth:`fit` runs the same NUTS fit as :func:`run_dlt_model` and
    stores the same ``idata`` on ``idata_``, and :meth:`predict` calls :func:`make_inference` with the hyperparameters
    the model was fitted with, so a forecast can no longer be made with different ``lev_sm`` / ``slp_sm`` / ``theta``
    than the fit. :meth:`predict` returns the ``(sample, time, series)`` layout of ``SSP.predict`` over the horizon,
    so ``aggregate_draws`` and model comparisons take both models the same way. The functions stay public, and their
    ``noise_dist`` calls work as before.

    Parameters
    ----------
    lev_sm : float
        Level smoothing factor.
    slp_sm : float
        Slope smoothing factor.
    theta : float
        Damping factor.
    regression_scheme : RegressionScheme | None
        Regressor signs and coefficient priors. When given, :meth:`fit` needs ``covariates_df`` and
        :meth:`predict` ``covariates_future``.
    pos_coef_sum_scale : float | None
        Scale (``> 0``) of a ``HalfNormal`` constraint on the sum of the positive (``"+"``) coefficients; see
        :func:`run_dlt_model`.
    obs : ObsFamily | None
        Observation family of the likelihood and the forecast noise, by default ``Normal()``; see
        :mod:`bunobee.models.obs`. ``DLT`` models real-valued ``y``, so the family must have real support and draw
        additive noise (:class:`~bunobee.models.obs.RealObsFamily`), e.g. ``Normal()`` or ``StudentT()``.
    noise_dist : str
        Shorthand for ``obs``: ``"normal"`` (default) is ``Normal()`` and ``"student_t"`` is
        ``StudentT(min_nu, max_nu)``. Leave it at ``"normal"`` when giving ``obs``.
    min_nu, max_nu : float
        Bounds of the uniform prior on the Student-t degrees of freedom, by default 5 and 40. Used only with
        ``noise_dist="student_t"``.
    inference : NUTS | SVI | MAP | None
        How :meth:`fit` fits the model, by default ``NUTS()``; see :mod:`bunobee.models.inference`. The model is
        one series, so ``SVI`` and ``MAP`` must leave ``subsample=None``.

    Examples
    --------
    >>> model = DLT(lev_sm=0.5, slp_sm=0.5, theta=0.8)
    >>> model.fit(y, mcmc_args={"num_warmup": 200, "num_samples": 200})  # doctest: +SKIP
    >>> forecast = model.predict(horizon=10)  # doctest: +SKIP
    >>> forecast["forecast_samples"].dims  # doctest: +SKIP
    ('sample', 'time', 'series')

    Raises
    ------
    ValueError
        If ``noise_dist`` / ``min_nu`` / ``max_nu`` or ``pos_coef_sum_scale`` are invalid, ``obs`` is given with
        ``noise_dist="student_t"``, or ``obs`` does not have real support (e.g. ``NegBin2()``).
    TypeError
        If ``obs`` is not an observation family that draws additive noise.
    """

    def __init__(
        self,
        lev_sm: float,
        slp_sm: float,
        theta: float,
        *,
        regression_scheme: Optional[RegressionScheme] = None,
        pos_coef_sum_scale: Optional[float] = None,
        noise_dist: str = "normal",
        min_nu: float = 5.0,
        max_nu: float = 40.0,
        inference: Optional[Inference] = None,
        obs: Optional[ObsFamily] = None,
    ) -> None:
        super().__init__(inference)
        if obs is None:
            obs = obs_from_noise_dist(noise_dist, min_nu, max_nu)
        elif noise_dist != "normal":
            raise ValueError(f"give obs or noise_dist, not both; got obs={obs!r} and noise_dist={noise_dist!r}")
        _check_obs(obs)
        if pos_coef_sum_scale is not None and not pos_coef_sum_scale > 0:
            raise ValueError(f"pos_coef_sum_scale must be positive, got {pos_coef_sum_scale}")
        self.lev_sm = lev_sm
        self.slp_sm = slp_sm
        self.theta = theta
        self.regression_scheme = regression_scheme
        self.pos_coef_sum_scale = pos_coef_sum_scale
        self.obs = obs
        self._covariates_train: Optional[pd.DataFrame] = None

    inference_methods = (NUTSInference, SVI, MAP)

    def _init_strategy(self) -> Callable:
        return init_to_median(num_samples=10)

    def model(self, y: jnp.ndarray, reg_input: Optional[Dict[str, Any]] = None) -> None:
        """:func:`dlt_model` with this instance's hyperparameters."""
        dlt_model(
            self.lev_sm,
            self.slp_sm,
            self.theta,
            y,
            reg_input=reg_input,
            pos_coef_sum_scale=self.pos_coef_sum_scale,
            obs=self.obs,
        )

    def fit(
        self,
        y: np.ndarray,
        covariates_df: Optional[pd.DataFrame] = None,
        *,
        mcmc_args: Optional[Dict[str, Any]] = None,
        seed: int = 0,
    ) -> "DLT":
        """Fit the model to ``y`` with its inference method and store the posterior on ``idata_``.

        Parameters
        ----------
        y : np.ndarray
            Observations, shape ``(n_steps,)``.
        covariates_df : pd.DataFrame | None
            Covariates, shape ``(n_steps, n_var)``, with a column per regressor of ``regression_scheme``. Required
            when the model has a ``regression_scheme`` and rejected when it has none.
        mcmc_args : dict | None
            Keyword arguments for ``numpyro.infer.MCMC`` for this fit, on top of the model's ``NUTS`` settings
            (:data:`~bunobee.models.base.DEFAULT_MCMC_ARGS` by default). Only for a model fitted by NUTS.
        seed : int
            Seed of the fit's ``jax.random.PRNGKey``, by default 0.

        Returns
        -------
        DLT
            ``self``, fitted. Under NUTS, ``idata_`` is the dataset :func:`run_dlt_model` returns for the same
            arguments, plus the ``inference`` attr.
        """
        _check_covariates(self.regression_scheme, covariates_df)
        reg_input, var_name = _dlt_reg_input(self.regression_scheme, covariates_df)
        _check_pos_coef_sum_scale(self.pos_coef_sum_scale, reg_input)
        self._fit(
            {"y": y, "reg_input": reg_input},
            n_train=len(y),
            mcmc_args=mcmc_args,
            seed=seed,
            context={"covariates_df": covariates_df, "var_name": var_name},
        )
        # predict continues the training covariates with the future ones
        self._covariates_train = covariates_df.loc[:, var_name] if covariates_df is not None else None
        return self

    def _to_idata(self, samples, inputs, context) -> xr.Dataset:
        return _dlt_idata(
            samples, inputs["y"], self.obs, self.regression_scheme, context["covariates_df"], context["var_name"]
        )

    def predict(
        self,
        horizon: Optional[int] = None,
        covariates_future: Optional[pd.DataFrame] = None,
        *,
        noise_embed: bool = False,
        transform_callback: Optional[Callable] = None,
        conditional_response: Optional[np.ndarray] = None,
        in_sample: bool = False,
        seed: int = 0,
    ) -> xr.Dataset:
        """Forecast the steps after the training end with :func:`make_inference`, in the layout of ``SSP.predict``.

        The inputs cover the forecast steps only, as in ``SSP.predict`` and ``HierarchicalCount.predict``: the
        training covariates are kept from :meth:`fit` and put in front of ``covariates_future``.

        Parameters
        ----------
        horizon : int | None
            Number of forecast steps after the training end. By default ``len(covariates_future)``; required without
            covariates. It may be 0 only with ``in_sample=True``, for the in-sample fit alone.
        covariates_future : pd.DataFrame | None
            Covariates of the forecast steps, shape ``(horizon, n_var)``, with a column per regressor of
            ``regression_scheme``. Required when the model has a ``regression_scheme`` and rejected when it has none.
        noise_embed : bool
            Add the observation noise to ``forecast_samples`` and return it as ``eps_samples``, by default ``False``.
        transform_callback : Callable | None
            Applied to ``forecast_samples`` only, e.g. to reverse a log transform.
        conditional_response : np.ndarray | None
            Actuals of the forecast steps that update the latent states, shape ``(horizon,)``: NaN makes a real
            forecast for its step and a finite value is used as the observation of its step; see
            :func:`make_inference`.
        in_sample : bool
            Put the in-sample fit of the training steps in front of the forecast. By default ``False``: only the
            ``horizon`` forecast steps.
        seed : int
            Seed of the ``jax.random.PRNGKey``, by default 0.

        Returns
        -------
        xr.Dataset
            ``forecast_samples`` and ``mu_samples`` (plus ``eps_samples`` with ``noise_embed``), dims
            ``(sample, time, series)`` with a ``series`` dim of size 1, as ``SSP.predict`` returns. ``time`` counts
            steps from the training start: ``T .. T+horizon-1`` after ``T`` training steps, or ``0 .. T+horizon-1``
            with ``in_sample=True``, and the boolean ``in_sample`` coord along it marks the training steps. The
            values are the matching steps of :func:`make_inference` with the same seed over the ``T + horizon``
            steps: ``mu_samples`` is ``dlt_comp_samples`` plus the summed ``reg_comp_samples`` and is left
            untransformed. Call :func:`make_inference` for the trend and regression components.

        Raises
        ------
        ValueError
            If ``covariates_future`` is missing, unexpected for the ``regression_scheme`` or lacks a regressor
            column, ``horizon`` is missing, negative, 0 without ``in_sample`` or not ``len(covariates_future)``, or
            ``conditional_response`` is not ``(horizon,)``.
        """
        _check_covariates(self.regression_scheme, covariates_future, name="covariates_future")
        n_train = self.n_train_
        horizon = _forecast_horizon(horizon, covariates_future, in_sample)
        covariates_df = None
        if covariates_future is not None:
            missing = [v for v in self._covariates_train.columns if v not in covariates_future.columns]
            if missing:
                raise ValueError(f"covariates_future lacks the regressor columns {missing}")
            covariates_df = pd.concat(
                [self._covariates_train, covariates_future.loc[:, self._covariates_train.columns]], ignore_index=True
            )
        if conditional_response is not None:
            conditional_response = np.asarray(conditional_response, dtype=float)
            if conditional_response.shape != (horizon,):
                raise ValueError(
                    f"conditional_response must cover the {horizon} forecast steps, shape ({horizon},); "
                    f"got {conditional_response.shape}"
                )
            # make_inference takes every step and ignores the training ones
            conditional_response = np.concatenate([np.full(n_train, np.nan), conditional_response])
        inference = make_inference(
            jax.random.PRNGKey(seed),
            self.idata_,
            self.lev_sm,
            self.slp_sm,
            self.theta,
            end_step=None if covariates_df is not None else n_train + horizon,
            covariates_df=covariates_df,
            transform_callback=transform_callback,
            noise_embed=noise_embed,
            conditional_response=conditional_response,
            obs=self.obs,
        )
        panel = _as_panel(inference, start=0 if in_sample else n_train, noise_embed=noise_embed)
        return self._with_time(panel, in_sample=in_sample)


def _forecast_horizon(horizon: Optional[int], covariates_future: Optional[pd.DataFrame], in_sample: bool) -> int:
    """The number of forecast steps of :meth:`DLT.predict`, from ``horizon`` or ``len(covariates_future)``."""
    if covariates_future is not None:
        if horizon is not None and horizon != len(covariates_future):
            raise ValueError(
                f"horizon ({horizon}) must be len(covariates_future) ({len(covariates_future)}); leave it out"
            )
        horizon = len(covariates_future)
    elif horizon is None:
        raise ValueError("horizon is required without covariates_future")
    horizon = operator.index(horizon)
    if horizon < 0:
        raise ValueError(f"horizon must be non-negative, got {horizon}")
    if horizon == 0 and not in_sample:
        raise ValueError(
            "the forecast needs at least one step past the train end, got horizon 0; "
            "pass in_sample=True for the in-sample fit"
        )
    return horizon


def _as_panel(inference: xr.Dataset, start: int, noise_embed: bool) -> xr.Dataset:
    """The steps of a :func:`make_inference` dataset from ``start`` on, as one series in the ``SSP.predict`` layout."""
    # (n_samples, n_steps)
    mu_samples = inference["dlt_comp_samples"].to_numpy()
    if "reg_comp_samples" in inference:
        mu_samples = mu_samples + np.sum(inference["reg_comp_samples"].to_numpy(), axis=-1)
    samples = {"mu_samples": mu_samples}
    if noise_embed:
        samples["eps_samples"] = inference["eps_samples"].to_numpy()
    samples["forecast_samples"] = inference["forecast_samples"].to_numpy()
    dims = ["sample", "time", "series"]
    # (n_samples, n_steps - start, 1)
    data_vars = {name: (dims, values[:, start:, None]) for name, values in samples.items()}
    coords = {
        "sample": np.arange(inference.sizes["sample"]),
        "time": np.arange(start, inference.sizes["time"]),
        "series": np.arange(1),
    }
    return xr.Dataset(data_vars=data_vars, coords=coords)


def _check_obs(obs: Any) -> None:
    """Raise unless ``obs`` is an observation family with real support that draws additive noise."""
    if not isinstance(obs, ObsFamily):
        raise TypeError(f"obs must be an observation family (see bunobee.models.obs), got {obs!r}")
    if obs.support != "real":
        raise ValueError(
            f"DLT models real-valued y, so obs needs real support; {type(obs).__name__} has support {obs.support!r}"
        )
    if not isinstance(obs, RealObsFamily):
        raise TypeError(f"DLT draws its state noise with obs.noise(key, params, shape), which {obs!r} lacks")


def _check_covariates(
    regression_scheme: Optional[RegressionScheme], covariates: Optional[pd.DataFrame], name: str = "covariates_df"
) -> None:
    """Raise unless the covariates (the argument ``name``) are given exactly when there is a ``regression_scheme``."""
    if regression_scheme is not None and covariates is None:
        raise ValueError(f"the model has a regression_scheme, so {name} is required")
    if regression_scheme is None and covariates is not None:
        raise ValueError(f"{name} was given but the model has no regression_scheme to use it")
