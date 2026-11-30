"""The filter-scale numbers of one SSP fit, checked once.

A multi-series filter is called with about a dozen arrays whose shapes must agree. :class:`StateSpace` holds them and
checks every shape against the number of states ``S``, series ``N`` and steps ``T`` when it is built, so a filter
taking one never has to. It is a JAX pytree, so it passes through ``jax.jit``, ``jax.vmap`` and ``jax.grad``.

The states follow a random walk: there is no transition matrix. The initial covariance ``P0`` and the process noise
``sigma_q`` are **diagonal**, one number per state, as every prior builder makes them. A filter that works with full
covariances expands them itself, e.g. ``jnp.diag(P0)`` and ``jnp.diag(sigma_q**2)``.

Where :class:`~bunobee.models.ssp.prior.SspPrior` is the natural-scale prior a user writes, a :class:`StateSpace` is
on the filter's scale (a-space for the log-intensity states of an EKF).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class StateSpace:
    """The arrays one SSP filter run needs, with their shapes checked.

    ``S`` is the number of states, ``N`` the number of series and ``T`` the number of steps; all three are read
    from ``Z``. ``P0`` and ``sigma_q`` are **diagonal**: one variance and one scale per state, not matrices.

    Parameters
    ----------
    a0 : jnp.ndarray, shape (S,)
        Initial state mean, on the filter's scale.
    P0 : jnp.ndarray, shape (S,)
        Diagonal of the initial state covariance: the variance of each state at the start. Not a matrix.
    Z : jnp.ndarray, shape (T, N, S)
        Design. ``Z[t, j]`` is the loading of series ``j`` on the states at step ``t``.
    sigma_h : jnp.ndarray, shape (N,)
        Observation noise scale (standard deviation) per series.
    sigma_q : jnp.ndarray, shape (S,)
        Diagonal process noise: the scale (standard deviation) of each state's random-walk step. Not a matrix.
    positivity : jnp.ndarray, shape (S,)
        Boolean, ``True`` for the states kept positive by the filter's link.
    a_obs : jnp.ndarray or None, shape (T, S)
        Disclosed state values per step, fused into the filter; ``None`` for none. Given with ``P_obs``.
    P_obs : jnp.ndarray or None, shape (T, S)
        Variances of ``a_obs``; ``inf`` where a state is not disclosed. Given with ``a_obs``.

    Raises
    ------
    ValueError
        If a field does not have its expected shape; the message names the field and the shape, or if only one of
        ``a_obs`` / ``P_obs`` is given.

    Notes
    -----
    Shapes are checked when the class is built directly. JAX rebuilds a :class:`StateSpace` from its leaves without
    the check (inside ``jax.vmap`` the leaves can carry a batch axis, or be the axis specs themselves), so a batch of
    them, e.g. ``jax.tree.map(lambda *x: jnp.stack(x), ss1, ss2)``, is a valid input to ``jax.vmap``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> ss = StateSpace(
    ...     a0=jnp.zeros(2), P0=jnp.ones(2), Z=jnp.ones((5, 3, 2)), sigma_h=jnp.ones(3),
    ...     sigma_q=jnp.full(2, 0.1), positivity=jnp.array([True, False]),
    ... )
    >>> ss.n_states, ss.n_series, ss.n_steps
    (2, 3, 5)
    """

    a0: jnp.ndarray  # (S,)
    P0: jnp.ndarray  # (S,) diagonal: the variance of each state at the start, not an (S, S) matrix
    Z: jnp.ndarray  # (T, N, S)
    sigma_h: jnp.ndarray  # (N,) observation noise scale per series
    sigma_q: jnp.ndarray  # (S,) diagonal process noise: the scale of each state's step, not an (S, S) matrix
    positivity: jnp.ndarray  # (S,) bool
    a_obs: jnp.ndarray | None = None  # (T, S) or None
    P_obs: jnp.ndarray | None = None  # (T, S) or None, with a_obs

    def __post_init__(self) -> None:
        for name in _FIELDS:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, jnp.asarray(value, dtype=bool if name == "positivity" else None))
        if self.Z.ndim != 3:
            raise ValueError(f"StateSpace: Z must have shape (T, N, S), got {tuple(self.Z.shape)}.")
        n_steps, n_series, n_states = self.Z.shape
        if (self.a_obs is None) != (self.P_obs is None):
            given, missing = ("a_obs", "P_obs") if self.P_obs is None else ("P_obs", "a_obs")
            raise ValueError(f"StateSpace: {given} is given without {missing}; give both or neither.")
        expected = {
            "a0": ("(S,)", (n_states,)),
            "P0": ("(S,), diagonal", (n_states,)),
            "sigma_h": ("(N,)", (n_series,)),
            "sigma_q": ("(S,), diagonal", (n_states,)),
            "positivity": ("(S,)", (n_states,)),
            "a_obs": ("(T, S)", (n_steps, n_states)),
            "P_obs": ("(T, S)", (n_steps, n_states)),
        }
        for name, (label, shape) in expected.items():
            value = getattr(self, name)
            if value is not None and tuple(value.shape) != shape:
                raise ValueError(
                    f"StateSpace: {name} must have shape {label} = {shape} for S={n_states}, N={n_series}, "
                    f"T={n_steps} (read from Z), got {tuple(value.shape)}."
                )

    @property
    def n_states(self) -> int:
        """Number of states ``S``."""
        return self.Z.shape[-1]

    @property
    def n_series(self) -> int:
        """Number of series ``N``."""
        return self.Z.shape[-2]

    @property
    def n_steps(self) -> int:
        """Number of steps ``T``."""
        return self.Z.shape[-3]


def _flatten(ss: StateSpace) -> tuple[tuple[Any, ...], None]:
    return tuple(getattr(ss, name) for name in _FIELDS), None


def _unflatten(_aux: None, children: tuple[Any, ...]) -> StateSpace:
    # Skip __post_init__: JAX rebuilds the class from batched leaves, tracers or axis specs.
    ss = object.__new__(StateSpace)
    for name, value in zip(_FIELDS, children, strict=True):
        object.__setattr__(ss, name, value)
    return ss


_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(StateSpace))
jax.tree_util.register_pytree_node(StateSpace, _flatten, _unflatten)
