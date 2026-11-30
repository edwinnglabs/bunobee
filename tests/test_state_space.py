"""Tests for the ``StateSpace`` container of the SSP filters."""

from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bunobee.models.ssp import StateSpace
from bunobee.models.ssp.state_space import __doc__ as module_doc

S, N, T = 3, 2, 5


def _arrays(with_obs: bool = True) -> dict:
    rng = np.random.default_rng(0)
    arrays = {
        "a0": rng.normal(size=S),
        "P0": np.full(S, 0.5),
        "Z": rng.normal(size=(T, N, S)),
        "sigma_h": np.full(N, 0.3),
        "sigma_q": np.full(S, 0.1),
        "positivity": np.array([True, False, True]),
    }
    if with_obs:
        arrays["a_obs"] = rng.normal(size=(T, S))
        arrays["P_obs"] = np.full((T, S), np.inf)
    return arrays


def test_builds_and_reads_sizes() -> None:
    ss = StateSpace(**_arrays())
    assert (ss.n_states, ss.n_series, ss.n_steps) == (S, N, T)
    assert isinstance(ss.a0, jax.Array)
    assert ss.positivity.dtype == jnp.bool_


def test_obs_are_optional() -> None:
    ss = StateSpace(**_arrays(with_obs=False))
    assert ss.a_obs is None and ss.P_obs is None


def test_is_frozen() -> None:
    ss = StateSpace(**_arrays())
    with pytest.raises(AttributeError):
        ss.a0 = jnp.zeros(S)


@pytest.mark.parametrize(
    ("name", "bad", "expected"),
    [
        ("a0", np.zeros(S + 1), "(S,) = (3,)"),
        ("P0", np.eye(S), "(S,), diagonal = (3,)"),
        ("sigma_h", np.ones(S), "(N,) = (2,)"),
        ("sigma_q", np.eye(S), "(S,), diagonal = (3,)"),
        ("positivity", np.ones(N, dtype=bool), "(S,) = (3,)"),
        ("a_obs", np.zeros((T - 1, S)), "(T, S) = (5, 3)"),
        ("P_obs", np.zeros((T, S + 1)), "(T, S) = (5, 3)"),
    ],
)
def test_wrong_shape_names_field_and_shape(name: str, bad: np.ndarray, expected: str) -> None:
    arrays = _arrays() | {name: bad}
    pattern = rf"{name} must have shape {re.escape(expected)}.*got {re.escape(str(bad.shape))}"
    with pytest.raises(ValueError, match=pattern):
        StateSpace(**arrays)


def test_z_must_be_3d() -> None:
    with pytest.raises(ValueError, match=re.escape("Z must have shape (T, N, S), got (5, 2)")):
        StateSpace(**(_arrays() | {"Z": np.zeros((T, N))}))


@pytest.mark.parametrize("given", ["a_obs", "P_obs"])
def test_obs_come_together(given: str) -> None:
    arrays = _arrays()
    arrays.pop("P_obs" if given == "a_obs" else "a_obs")
    with pytest.raises(ValueError, match=f"{given} is given without"):
        StateSpace(**arrays)


def _predicted_mean(ss: StateSpace) -> jnp.ndarray:
    return jnp.einsum("tns,s->tn", ss.Z, ss.a0) + ss.sigma_h.sum() + ss.P0.sum() + ss.sigma_q.sum()


def test_pytree_round_trip() -> None:
    ss = StateSpace(**_arrays())
    leaves, treedef = jax.tree.flatten(ss)
    assert len(leaves) == 8
    rebuilt = jax.tree.unflatten(treedef, leaves)
    assert isinstance(rebuilt, StateSpace)
    np.testing.assert_array_equal(rebuilt.Z, ss.Z)
    assert len(jax.tree.leaves(StateSpace(**_arrays(with_obs=False)))) == 6


def test_passes_through_jit() -> None:
    ss = StateSpace(**_arrays())
    np.testing.assert_allclose(jax.jit(_predicted_mean)(ss), _predicted_mean(ss), rtol=1e-6)

    @jax.jit
    def shifted(ss: StateSpace) -> StateSpace:
        return StateSpace(**{f: getattr(ss, f) for f in ("P0", "Z", "sigma_h", "sigma_q", "positivity")}, a0=ss.a0 + 1)

    out = shifted(ss)
    assert isinstance(out, StateSpace)
    np.testing.assert_allclose(out.a0, ss.a0 + 1, rtol=1e-6)


def test_passes_through_vmap() -> None:
    batch = [StateSpace(**(_arrays() | {"a0": np.full(S, float(i))})) for i in range(4)]
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *batch)
    assert stacked.a0.shape == (4, S) and stacked.n_states == S

    out = jax.vmap(_predicted_mean)(stacked)
    assert out.shape == (4, T, N)
    for i, ss in enumerate(batch):
        np.testing.assert_allclose(out[i], _predicted_mean(ss), rtol=1e-5)

    # Map over a0 only: the in_axes spec is itself a StateSpace whose leaves are axes.
    leaves, treedef = jax.tree.flatten(batch[0])
    axes = jax.tree.unflatten(treedef, [0] + [None] * (len(leaves) - 1))
    only_a0 = jax.tree.unflatten(treedef, [stacked.a0, *leaves[1:]])
    out_a0 = jax.vmap(_predicted_mean, in_axes=(axes,))(only_a0)
    np.testing.assert_allclose(out_a0, out, rtol=1e-5)


def test_built_inside_vmap() -> None:
    arrays = _arrays()

    def build(a0: jnp.ndarray) -> jnp.ndarray:
        return _predicted_mean(StateSpace(**(arrays | {"a0": a0})))

    out = jax.vmap(build)(jnp.zeros((4, S)))
    assert out.shape == (4, T, N)


def test_docs_say_p0_and_sigma_q_are_diagonal() -> None:
    assert "diagonal" in module_doc.lower()
    doc = StateSpace.__doc__
    for name in ("P0", "sigma_q"):
        entry = re.search(rf"^    {name} : .*?(?=^    \w+ :|^    Raises)", doc, re.M | re.S).group(0)
        assert "diagonal" in entry.lower(), name
