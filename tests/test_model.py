"""Tests for vardax._src.model."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import pytest

from vardax import Batch2D, ConvAEPrior2D, FourDVarNet1D, FourDVarNet2D
from vardax.adjoints import OneStepAdjoint


class TestFourDVarNet1D:
    @pytest.mark.slow
    def test_output_shape(self, rng, batch_1d):
        B, T, N = batch_1d.input.shape
        model = FourDVarNet1D(
            state_dim=N,
            n_time=T,
            latent_dim=8,
            hidden_dim=16,
            n_solver_steps=2,
            key=rng,
        )
        out = model(batch_1d)
        assert out.shape == (B, T, N)


class TestFourDVarNet2D:
    @pytest.mark.slow
    def test_output_shape(self, rng, batch_2d):
        B, T, H, W = batch_2d.input.shape
        model = FourDVarNet2D(
            n_time=T,
            height=H,
            width=W,
            latent_dim=8,
            hidden_dim=8,
            n_solver_steps=2,
            key=rng,
        )
        out = model(batch_2d)
        assert out.shape == (B, T, H, W)

    def test_implicit_adjoint_raises(self, rng, batch_2d):
        _B, T, H, W = batch_2d.input.shape
        model = FourDVarNet2D(
            n_time=T,
            height=H,
            width=W,
            latent_dim=8,
            hidden_dim=8,
            n_solver_steps=2,
            solver_adjoint=optx.ImplicitAdjoint(),
            key=rng,
        )
        with pytest.raises(NotImplementedError):
            model(batch_2d)

    def test_no_step_returns_the_first_guess(self, rng, batch_2d):
        """Without a step the answer is the start: the guess, or m ⊙ y."""
        _B, T, H, W = batch_2d.input.shape
        prior = ConvAEPrior2D(n_time=T, latent_channels=2, key=rng)
        model = FourDVarNet2D(
            n_time=T,
            height=H,
            width=W,
            hidden_dim=2,
            n_solver_steps=0,
            prior=prior,
            key=rng,
        )
        assert model.prior is prior
        guess = jnp.full_like(batch_2d.input, 0.3)
        started = Batch2D(batch_2d.input, batch_2d.mask, first_guess=guess)
        assert jnp.allclose(model(started), guess)
        assert jnp.allclose(model(batch_2d), batch_2d.mask * batch_2d.input)

    def test_it_trains_with_a_convolutional_prior(self, rng, batch_2d):
        _B, T, H, W = batch_2d.input.shape
        model = FourDVarNet2D(
            n_time=T,
            height=H,
            width=W,
            hidden_dim=2,
            n_solver_steps=1,
            prior=ConvAEPrior2D(n_time=T, latent_channels=2, key=rng),
            key=rng,
        )

        @eqx.filter_grad
        def gradient(net):
            return jnp.mean((net(batch_2d) - batch_2d.target) ** 2)

        for weight in jax.tree.leaves(eqx.filter(gradient(model).prior, eqx.is_array)):
            assert jnp.all(jnp.isfinite(weight))
            assert jnp.any(weight != 0.0)


class TestFourDVarNet1DAdjointDispatch:
    """Test that ``solver_adjoint`` selects the correct inner path."""

    @pytest.mark.parametrize(
        "adjoint",
        [
            optx.RecursiveCheckpointAdjoint(),
            OneStepAdjoint(),
            optx.ImplicitAdjoint(),
        ],
        ids=["recursive_checkpoint", "one_step", "implicit"],
    )
    def test_output_shape(self, rng, batch_1d, adjoint):
        B, T, N = batch_1d.input.shape
        model = FourDVarNet1D(
            state_dim=N,
            n_time=T,
            latent_dim=8,
            hidden_dim=16,
            n_solver_steps=3,
            solver_adjoint=adjoint,
            key=rng,
        )
        out = model(batch_1d)
        assert out.shape == (B, T, N)

    @pytest.mark.slow
    def test_one_step_gradients_are_finite(self, rng, batch_1d):
        import equinox as eqx

        _B, T, N = batch_1d.input.shape
        model = FourDVarNet1D(
            state_dim=N,
            n_time=T,
            latent_dim=8,
            hidden_dim=16,
            n_solver_steps=3,
            solver_adjoint=OneStepAdjoint(),
            key=rng,
        )

        def loss_fn(model):
            x_hat = model(batch_1d)
            return jnp.mean((x_hat - batch_1d.target) ** 2)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        assert jnp.isfinite(loss)
        leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
        assert all(jnp.all(jnp.isfinite(g)) for g in leaves)

    def test_default_is_recursive_checkpoint(self, rng, batch_1d):
        """No ``solver_adjoint`` arg → default to ``RecursiveCheckpointAdjoint``."""
        _B, T, N = batch_1d.input.shape
        model = FourDVarNet1D(
            state_dim=N,
            n_time=T,
            latent_dim=8,
            hidden_dim=16,
            n_solver_steps=3,
            key=rng,
        )
        assert isinstance(model.solver_adjoint, optx.RecursiveCheckpointAdjoint)
