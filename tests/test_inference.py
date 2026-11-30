"""Tests of :mod:`bunobee.models.inference`: NUTS, SVI and MAP behind ``Forecaster``.

``Pooled`` is a toy model with a series plate: a shared mean ``mu`` and one offset ``alpha`` per series. It checks the
parts no real model exercises yet, subsampling the series plate above all. The fits are tiny on purpose.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pytest
import xarray as xr
from numpyro import distributions as dist
from numpyro.infer import MCMC
from numpyro.infer import NUTS as NUTSKernel

from bunobee.hierarchy import Hierarchy, Level
from bunobee.models.base import Forecaster, NotFittedError
from bunobee.models.inference import (
    GUIDES,
    MAP,
    NUTS,
    SVI,
    Inference,
    Posterior,
    _posterior_sites,
    _stratum_sizes,
    _subsample_plate,
)

N_STEPS, N_SERIES = 30, 12
NUTS_ARGS = {"num_warmup": 30, "num_samples": 30}


class Pooled(Forecaster):
    """``y[t, j] ~ N(mu + alpha[j], 0.5)`` with ``alpha[j] ~ N(0, 1)``, over a subsamplable ``"series"`` plate."""

    inference_methods = (NUTS, SVI, MAP)
    series_plate = "series"

    def __init__(self, inference: Inference | None = None) -> None:
        super().__init__(inference)

    def model(self, y: jnp.ndarray) -> None:
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        with numpyro.plate(self.series_plate, y.shape[1]) as idx:
            alpha = numpyro.sample("alpha", dist.Normal(0.0, 1.0))
            numpyro.deterministic("level", mu + alpha)
            with numpyro.plate("time", y.shape[0], dim=-2):
                numpyro.sample("obs", dist.Normal(mu + alpha, 0.5), obs=y[:, idx])

    def fit(self, y: np.ndarray, *, mcmc_args=None, seed: int = 0) -> Pooled:
        return self._fit({"y": jnp.asarray(y)}, n_train=y.shape[0], mcmc_args=mcmc_args, seed=seed)

    def _to_idata(self, samples, inputs, context) -> xr.Dataset:
        dims = {"mu": ("chain", "draw"), "alpha": ("chain", "draw", "series"), "level": ("chain", "draw", "series")}
        return xr.Dataset({name: (dims[name], np.asarray(value)) for name, value in samples.items()})

    def predict(self) -> xr.Dataset:
        return self.idata_[["level"]]


class NoPlate(Pooled):
    """``Pooled`` without a declared series plate, so it cannot be subsampled."""

    series_plate = None

    def model(self, y: jnp.ndarray) -> None:
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        numpyro.sample("obs", dist.Normal(mu, 0.5), obs=y)


#: Group of each series of ``Grouped``: groups of 6, 3, 2 and 1 series.
GROUPS = np.array([0] * 6 + [1] * 3 + [2] * 2 + [3])


class Grouped(Pooled):
    """``Pooled`` with a hierarchy, whose model records the series of every step's plate."""

    def __init__(self, inference: Inference | None = None) -> None:
        super().__init__(inference)
        self.hierarchy = Hierarchy((Level("group", GROUPS, list("abcd")),))
        self.batches: list[np.ndarray] = []

    def model(self, y: jnp.ndarray) -> None:
        mu = numpyro.sample("mu", dist.Normal(0.0, 10.0))
        with numpyro.plate(self.series_plate, y.shape[1]) as idx:
            jax.debug.callback(lambda batch: self.batches.append(np.asarray(batch)), idx)
            alpha = numpyro.sample("alpha", dist.Normal(0.0, 1.0))
            numpyro.deterministic("level", mu + alpha)
            with numpyro.plate("time", y.shape[0], dim=-2):
                numpyro.sample("obs", dist.Normal(mu + alpha, 0.5), obs=y[:, idx])


def _constant(count):
    return 0.05


@pytest.fixture(scope="module")
def pooled_y() -> np.ndarray:
    rng = np.random.default_rng(0)
    alpha = np.linspace(-1.0, 1.0, N_SERIES)
    return 2.0 + alpha + rng.normal(scale=0.5, size=(N_STEPS, N_SERIES))


class TestNUTS:
    def test_defaults_match_the_old_mcmc_args(self):
        assert NUTS().mcmc_args == {"num_warmup": 500, "num_samples": 500, "num_chains": 1, "progress_bar": False}

    def test_updated_puts_mcmc_args_on_top(self):
        nuts = NUTS(num_chains=2, thinning=2, kernel_args={"target_accept_prob": 0.9}).updated({"num_samples": 10})
        assert nuts.mcmc_args == {
            "num_warmup": 500,
            "num_samples": 10,
            "num_chains": 2,
            "progress_bar": False,
            "thinning": 2,
        }
        assert nuts.kernel_args == {"target_accept_prob": 0.9}

    def test_run_is_mcmc_with_the_model_init_strategy(self, pooled_y):
        model = Pooled(NUTS(**NUTS_ARGS)).fit(pooled_y, seed=4)
        kernel = NUTSKernel(model.model, init_strategy=model._init_strategy())
        mcmc = MCMC(kernel, **NUTS(**NUTS_ARGS).mcmc_args)
        mcmc.run(jax.random.PRNGKey(4), y=jnp.asarray(pooled_y))
        expected = mcmc.get_samples(group_by_chain=True)
        for name in ("mu", "alpha", "level"):
            np.testing.assert_array_equal(model.idata_[name].values, np.asarray(expected[name]))
        assert model.idata_.attrs["inference"] == "NUTS"
        assert isinstance(model.mcmc_, MCMC)


class TestSVI:
    @pytest.mark.parametrize("inference", [SVI(steps=300, num_draws=20), MAP(steps=300)], ids=["svi", "map"])
    def test_fit_keeps_chain_and_draw_dims(self, pooled_y, inference):
        model = Pooled(inference).fit(pooled_y)
        idata = model.idata_
        assert idata["alpha"].dims == ("chain", "draw", "series")
        assert idata.sizes["chain"] == 1
        assert idata.sizes["draw"] == inference.num_draws
        assert idata.attrs["inference"] == inference.name
        assert model.losses_.shape == (300,)
        assert set(model.params_) and callable(model.guide_)
        # The deterministic sites are computed at the guide's draws.
        np.testing.assert_allclose(idata["level"].values, idata["mu"].values[..., None] + idata["alpha"].values)

    def test_recovers_the_series_means(self, pooled_y):
        idata = Pooled(MAP(steps=1000, peak_lr=0.1)).fit(pooled_y).idata_
        np.testing.assert_allclose(idata["level"].values[0, 0], pooled_y.mean(axis=0), atol=0.1)

    def test_subsample_fits_more_series_than_k(self, pooled_y):
        k = 4
        model = Pooled(SVI(subsample=k, steps=1500, peak_lr=0.1, num_draws=50)).fit(pooled_y)
        idata = model.idata_
        assert idata.sizes["series"] == N_SERIES > k
        # Each step saw k series: the guide was traced on a subsample of the plate.
        assert model.guide_.prototype_trace["alpha"]["value"].shape == (k,)
        assert model.guide_.prototype_trace["series"]["args"] == (N_SERIES, k)
        assert np.isfinite(model.losses_).all()
        # Every series is fitted, not only the last subsample.
        level = idata["level"].mean(("chain", "draw")).values
        np.testing.assert_allclose(level, pooled_y.mean(axis=0), atol=0.3)
        assert model.params_["alpha_auto_loc"].shape == (N_SERIES,)

    def test_subsample_larger_than_the_plate_raises(self, pooled_y):
        with pytest.raises(ValueError, match="more than"):
            Pooled(SVI(subsample=N_SERIES + 1, steps=10)).fit(pooled_y)

    def test_mcmc_args_are_for_nuts_only(self, pooled_y):
        with pytest.raises(ValueError, match="only applies to NUTS"):
            Pooled(MAP(steps=10)).fit(pooled_y, mcmc_args=NUTS_ARGS)

    def test_extras_of_the_other_method_raise(self, pooled_y):
        model = Pooled(MAP(steps=10)).fit(pooled_y)
        with pytest.raises(AttributeError, match="fitted by MAP"):
            model.mcmc_
        nuts = Pooled(NUTS(**NUTS_ARGS)).fit(pooled_y)
        with pytest.raises(AttributeError, match="fitted by NUTS"):
            nuts.guide_

    @pytest.mark.parametrize("name", ["guide_", "params_", "losses_"])
    def test_extras_before_fit_raise(self, name):
        with pytest.raises(NotFittedError):
            getattr(Pooled(SVI()), name)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"guide": "flow"}, "guide"),
            ({"subsample": 0}, "subsample"),
            ({"steps": 0}, "steps"),
            ({"num_draws": 0}, "num_draws"),
            ({"peak_lr": 0.0}, "peak_lr"),
            ({"clip_norm": -1.0}, "clip_norm"),
            ({"schedule": 0.01}, "schedule"),
        ],
    )
    def test_rejects_bad_settings(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            SVI(**kwargs)

    def test_schedule_replaces_the_cosine_one_cycle(self, pooled_y):
        rates = []

        def schedule(count):
            rates.append(count)
            return 0.05

        model = Pooled(MAP(steps=200, schedule=schedule)).fit(pooled_y)
        # The optimiser asked the schedule for its rate, and a constant rate still fits.
        assert rates
        np.testing.assert_allclose(model.idata_["level"].values[0, 0], pooled_y.mean(axis=0), atol=0.3)

    def test_schedule_none_is_the_cosine_one_cycle(self, pooled_y):
        import optax

        cosine = optax.cosine_onecycle_schedule(transition_steps=300, peak_value=0.03)
        by_default = Pooled(SVI(steps=300, num_draws=5)).fit(pooled_y, seed=2)
        explicit = Pooled(SVI(steps=300, num_draws=5, schedule=cosine)).fit(pooled_y, seed=2)
        np.testing.assert_allclose(by_default.losses_, explicit.losses_, rtol=1e-6)

    @pytest.mark.parametrize("subsample", [None, 4], ids=["whole", "subsample"])
    def test_defaults_keep_the_fit_of_before(self, pooled_y, subsample):
        """The fit with no ``stratify_by`` or ``average_last`` is the plain ``numpyro`` SVI run it always was."""
        import optax
        from numpyro.infer import SVI as NumPyroSVI
        from numpyro.infer import Predictive, Trace_ELBO
        from numpyro.optim import optax_to_numpyro

        inference = SVI(subsample=subsample, steps=200, num_draws=10)
        model = Pooled(inference).fit(pooled_y, seed=3)

        inputs = {"y": jnp.asarray(pooled_y)}
        fit_key, draw_key = jax.random.split(jax.random.PRNGKey(3))
        schedule = optax.cosine_onecycle_schedule(transition_steps=200, peak_value=0.03)
        optim = optax_to_numpyro(optax.chain(optax.clip_by_global_norm(10.0), optax.adam(schedule)))
        train_model = model.model if subsample is None else _subsample_plate(model.model, "series", subsample)
        guide = GUIDES["normal"](train_model, init_loc_fn=model._init_strategy())
        result = NumPyroSVI(train_model, guide, optim, Trace_ELBO()).run(fit_key, 200, progress_bar=False, **inputs)
        draw_guide = guide if subsample is None else GUIDES["normal"](model.model, init_loc_fn=model._init_strategy())
        draws = Predictive(
            model.model,
            guide=draw_guide,
            params=result.params,
            num_samples=10,
            return_sites=_posterior_sites(model.model, inputs),
        )(draw_key, **inputs)

        np.testing.assert_array_equal(model.losses_, result.losses)
        for name, value in result.params.items():
            np.testing.assert_array_equal(model.params_[name], value)
        np.testing.assert_array_equal(model.idata_["alpha"].values[0], draws["alpha"])


class TestStratify:
    def test_every_group_is_in_every_minibatch(self, pooled_y):
        k, steps = 4, 100
        model = Grouped(SVI(subsample=k, steps=steps, num_draws=5, stratify_by="group"))
        model.fit(pooled_y)
        batches = [batch for batch in model.batches if batch.shape == (k,)]
        # Every step's minibatch, of the model replaying the guide's, is one distinct series of each group.
        assert len(batches) >= steps
        for batch in batches:
            assert len(set(batch.tolist())) == k
            np.testing.assert_array_equal(np.sort(GROUPS[batch]), np.arange(4))
        # The group of one series is always in; the others' series are drawn at random.
        assert len({tuple(np.sort(batch)) for batch in batches}) > 1

    def test_uniform_subsample_misses_groups(self, pooled_y):
        model = Grouped(SVI(subsample=4, steps=100, num_draws=5))
        model.fit(pooled_y)
        batches = [batch for batch in model.batches if batch.shape == (4,)]
        assert any(len(set(GROUPS[batch])) < 4 for batch in batches)

    def test_larger_subsample_follows_the_group_sizes(self, pooled_y):
        model = Grouped(SVI(subsample=8, steps=50, num_draws=5, stratify_by="group"))
        model.fit(pooled_y)
        for batch in (batch for batch in model.batches if batch.shape == (8,)):
            np.testing.assert_array_equal(np.bincount(GROUPS[batch], minlength=4), [4, 2, 1, 1])

    def test_level_or_its_name(self, pooled_y):
        by_name = Grouped(SVI(subsample=4, steps=50, num_draws=5, stratify_by="group")).fit(pooled_y, seed=1)
        level = by_name.hierarchy["group"]
        by_level = Pooled(SVI(subsample=4, steps=50, num_draws=5, stratify_by=level)).fit(pooled_y, seed=1)
        np.testing.assert_allclose(by_name.losses_, by_level.losses_, rtol=1e-6)

    def test_fits_every_series(self, pooled_y):
        model = Grouped(SVI(subsample=4, steps=1500, peak_lr=0.1, num_draws=50, stratify_by="group"))
        idata = model.fit(pooled_y).idata_
        assert np.isfinite(model.losses_).all()
        level = idata["level"].mean(("chain", "draw")).values
        np.testing.assert_allclose(level, pooled_y.mean(axis=0), atol=0.3)

    def test_model_with_no_hierarchy_raises(self, pooled_y):
        with pytest.raises(ValueError, match="has no hierarchy"):
            Pooled(SVI(subsample=4, steps=10, stratify_by="group")).fit(pooled_y)

    def test_subsample_below_the_groups_raises(self, pooled_y):
        with pytest.raises(ValueError, match="between the 4 groups"):
            Grouped(SVI(subsample=3, steps=10, stratify_by="group")).fit(pooled_y)

    def test_level_of_other_series_raises(self, pooled_y):
        level = Level("other", np.zeros(5, dtype=np.int64), ["x"])
        with pytest.raises(ValueError, match="groups 5 series"):
            Pooled(SVI(subsample=4, steps=10, stratify_by=level)).fit(pooled_y)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [({"stratify_by": "group"}, "needs subsample"), ({"subsample": 4, "stratify_by": 3}, "stratify_by")],
    )
    def test_rejects_bad_settings(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            SVI(**kwargs)

    @pytest.mark.parametrize(
        ("size", "expected"), [(4, [1, 1, 1, 1]), (6, [3, 1, 1, 1]), (8, [4, 2, 1, 1]), (12, [6, 3, 2, 1])]
    )
    def test_stratum_sizes(self, size, expected):
        assert _stratum_sizes(GROUPS, size).tolist() == expected

    def test_repr_shows_the_settings(self):
        assert repr(SVI(subsample=4, stratify_by="group", average_last=5)).endswith(
            "stratify_by='group', average_last=5)"
        )
        assert "stratify_by" not in repr(SVI())
        assert repr(MAP(subsample=4, stratify_by="group")).endswith("subsample=4, stratify_by='group')")


class TestAverageLast:
    @pytest.mark.parametrize("cls", [SVI, MAP], ids=["svi", "map"])
    def test_is_the_mean_of_the_last_steps(self, pooled_y, cls):
        steps, n = 40, 3
        averaged = Pooled(cls(steps=steps, schedule=_constant, average_last=n)).fit(pooled_y, seed=5)
        # On a constant rate, a fit of m steps stops where the averaged run was at step m.
        lasts = [
            Pooled(cls(steps=m, schedule=_constant)).fit(pooled_y, seed=5).params_
            for m in range(steps - n + 1, steps + 1)
        ]
        assert set(averaged.params_) == set(lasts[0])
        for name, value in averaged.params_.items():
            np.testing.assert_allclose(value, np.mean([p[name] for p in lasts], axis=0), rtol=1e-5, atol=1e-6)
        assert averaged.losses_.shape == (steps,)

    def test_last_one_is_the_default_fit(self, pooled_y):
        default = Pooled(SVI(subsample=4, steps=100, num_draws=5)).fit(pooled_y, seed=2)
        last = Pooled(SVI(subsample=4, steps=100, num_draws=5, average_last=1)).fit(pooled_y, seed=2)
        np.testing.assert_allclose(last.losses_, default.losses_, rtol=1e-6)
        for name, value in default.params_.items():
            np.testing.assert_allclose(last.params_[name], value, rtol=1e-6)

    def test_every_step(self, pooled_y):
        model = Pooled(SVI(steps=20, num_draws=5, average_last=20)).fit(pooled_y)
        assert model.losses_.shape == (20,)
        assert np.isfinite(model.idata_["alpha"].values).all()

    def test_posterior_is_drawn_at_the_averaged_params(self, pooled_y):
        model = Pooled(MAP(steps=300, peak_lr=0.1, average_last=50)).fit(pooled_y)
        np.testing.assert_allclose(model.idata_["alpha"].values[0, 0], model.params_["alpha_auto_loc"], rtol=1e-6)

    @pytest.mark.parametrize("average_last", [0, 11, 2.5])
    def test_rejects_bad_settings(self, average_last):
        with pytest.raises(ValueError, match="average_last"):
            SVI(steps=10, average_last=average_last)


class TestAccepts:
    def test_default_is_nuts(self):
        assert isinstance(Pooled().inference, NUTS)

    def test_methods_follow_the_protocol(self):
        for inference in (NUTS(), SVI(), MAP()):
            assert isinstance(inference, Inference)

    def test_unaccepted_method_raises_at_construction(self):
        class NutsOnly(Pooled):
            inference_methods = (NUTS,)

        with pytest.raises(ValueError, match="accepts inference by NUTS"):
            NutsOnly(SVI())

    def test_subsample_without_a_series_plate_raises_at_construction(self):
        with pytest.raises(ValueError, match="no series plate"):
            NoPlate(SVI(subsample=4))
        assert isinstance(NoPlate(SVI()).inference, SVI)

    def test_posterior_is_frozen(self):
        posterior = Posterior({}, "NUTS")
        with pytest.raises(AttributeError):
            posterior.method = "SVI"
