"""Tests for vardax._src.priors."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from vardax import (
    BilinAEPrior1D,
    BilinAEPrior2D,
    BilinAEPrior2DMultivar,
    ConfigurationError,
    ConvAEPrior1D,
    ConvAEPrior2D,
    L63Prior,
    L96Prior,
    MLPAEPrior1D,
    ShapeError,
)


class TestBilinAEPrior1D:
    def test_output_shape(self, rng, batch_1d):
        model = BilinAEPrior1D(state_dim=16, latent_dim=8, n_time=5, key=rng)
        out = model(batch_1d.input)
        assert out.shape == batch_1d.input.shape

    def test_encode_decode_shapes(self, rng, batch_1d):
        model = BilinAEPrior1D(state_dim=16, latent_dim=8, n_time=5, key=rng)
        z = model.encode(batch_1d.input)
        assert z.shape == (batch_1d.input.shape[0], 8)
        decoded = model.decode(z)
        assert decoded.shape == batch_1d.input.shape


class TestMLPAEPrior1D:
    def test_output_shape(self, rng, batch_1d):
        model = MLPAEPrior1D(
            state_dim=16, latent_dim=8, hidden_dim=32, n_time=5, key=rng
        )
        out = model(batch_1d.input)
        assert out.shape == batch_1d.input.shape


class TestBilinAEPrior2D:
    @pytest.mark.slow
    def test_output_shape(self, rng, batch_2d):
        _, T, H, W = batch_2d.input.shape
        model = BilinAEPrior2D(latent_dim=16, n_time=T, height=H, width=W, key=rng)
        out = model(batch_2d.input)
        assert out.shape == batch_2d.input.shape


class TestBilinAEPrior2DMultivar:
    @pytest.mark.slow
    def test_output_shape(self, rng, batch_2d_multivar):
        _, T, C, H, W = batch_2d_multivar.input.shape
        model = BilinAEPrior2DMultivar(
            latent_dim=16,
            n_time=T,
            n_channels=C,
            height=H,
            width=W,
            key=rng,
        )
        out = model(batch_2d_multivar.input)
        assert out.shape == batch_2d_multivar.input.shape


class TestL63Prior:
    def test_output_shape(self, rng):
        model = L63Prior(latent_dim=3, hidden_dim=16, state_dim=3, key=rng)
        x = jnp.ones((4, 3))
        out = model(x)
        assert out.shape == (4, 3)


class TestL96Prior:
    @pytest.mark.slow
    def test_output_shape(self, rng):
        model = L96Prior(latent_dim=16, hidden_dim=64, state_dim=40, key=rng)
        x = jnp.ones((4, 40))
        out = model(x)
        assert out.shape == (4, 40)

    def test_custom_state_size(self, rng):
        model = L96Prior(latent_dim=8, hidden_dim=32, state_dim=20, key=rng)
        x = jnp.ones((2, 20))
        out = model(x)
        assert out.shape == (2, 20)


class TestConvAEPrior1D:
    def test_output_shape(self, rng):
        model = ConvAEPrior1D(latent_channels=8, kernel_size=3, n_time=5, key=rng)
        x = jnp.ones((2, 5, 40))
        out = model(x)
        assert out.shape == (2, 5, 40)

    def test_small_spatial_dim(self, rng):
        model = ConvAEPrior1D(latent_channels=4, kernel_size=3, n_time=3, key=rng)
        x = jnp.ones((2, 3, 10))
        out = model(x)
        assert out.shape == (2, 3, 10)


class TestConvAEPrior2D:
    def test_the_weights_do_not_grow_with_the_patch(self, rng):
        prior = ConvAEPrior2D(n_time=7, key=rng)
        weights = sum(
            leaf.size for leaf in jax.tree.leaves(eqx.filter(prior, eqx.is_array))
        )
        # 9 weights and a bias per pair of channels: 7 → 64, 3 × 64 → 64, 128 → 7
        assert weights == 9 * (7 * 64 + 3 * 64 * 64 + 128 * 7) + 4 * 64 + 7
        assert prior(jnp.ones((1, 7, 9, 12))).shape == (1, 7, 9, 12)

    def test_it_is_the_formula_on_the_full_grid(self, rng):
        prior = ConvAEPrior2D(n_time=2, latent_channels=3, coarsening=1, key=rng)
        x = jax.random.normal(rng, (1, 2, 5, 6))
        h = jax.nn.relu(prior._enc_conv(x[0]))
        product = prior._bilin_conv_a(h) * prior._bilin_conv_b(h)
        expected = prior._dec_conv(jnp.concatenate([prior._linear_conv(h), product]))
        assert jnp.allclose(prior(x)[0], expected, atol=1e-6)

    def test_bad_settings_are_refused(self, rng):
        with pytest.raises(ConfigurationError, match="kernel_size"):
            ConvAEPrior2D(n_time=2, kernel_size=4, key=rng)
        with pytest.raises(ConfigurationError, match="coarsening"):
            ConvAEPrior2D(n_time=2, coarsening=0, key=rng)
        with pytest.raises(ShapeError, match="time dimension"):
            ConvAEPrior2D(n_time=2, latent_channels=2, key=rng)(jnp.ones((1, 3, 4, 4)))
