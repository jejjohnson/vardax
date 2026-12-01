"""Tests for the update rules in vardax._src.grad_mod."""

import equinox as eqx
import geonnax.layers as gl
import jax
import jax.numpy as jnp
import optax
import pytest

from vardax import GradientDescent, GradModulator, OptaxRule, RecurrentRule


def _reference_lstm_update(rule, grad, x, carry):
    """The ConvLSTM rule written out from its equations, for one window."""
    stacked = jnp.concatenate([grad, x])
    cell = rule.cell
    activations = cell.input_conv(stacked) + cell.hidden_conv(carry.hidden)
    i, f, g, o = jnp.split(activations, 4)
    new_cell = jax.nn.sigmoid(f) * carry.cell + jax.nn.sigmoid(i) * jnp.tanh(g)
    new_hidden = jax.nn.sigmoid(o) * jnp.tanh(new_cell)
    update = -rule.step_size * grad - rule.output_scale * rule.readout(new_hidden)
    return update, new_hidden, new_cell


class TestGradientDescent:
    def test_update_is_minus_step_times_gradient(self):
        rule = GradientDescent(step_size=0.3)
        grad = jnp.arange(4.0)
        update, carry = rule(grad, jnp.zeros(4), rule.init_carry(grad))
        assert jnp.allclose(update, -0.3 * grad)
        assert carry is None

    def test_is_a_grad_modulator(self):
        assert isinstance(GradientDescent(0.1), GradModulator)


class TestOptaxRule:
    def test_sgd_equals_gradient_descent(self):
        grad = jnp.stack([jnp.linspace(-1.0, 0.0, 3), jnp.linspace(0.0, 1.0, 3)])
        x = jnp.zeros((2, 3))
        sgd = OptaxRule(optax.sgd(0.2))
        update, _ = sgd(grad, x, sgd.init_carry(x))
        expected, _ = GradientDescent(0.2)(grad, x, None)
        assert jnp.allclose(update, expected)

    def test_adam_carries_its_moments(self):
        rule = OptaxRule(optax.adam(0.1))
        x = jnp.zeros(3)
        _, carry = rule(jnp.ones(3), x, rule.init_carry(x))
        assert int(carry[0].count) == 1


class TestRecurrentRule:
    @pytest.mark.parametrize("nd", [1, 2, 3])
    @pytest.mark.parametrize("cell", ["lstm", "gru"])
    def test_shapes(self, nd, cell):
        rule = RecurrentRule.init(3, 4, nd, key=jax.random.PRNGKey(0), cell=cell)
        x = jnp.ones((3, *(5,) * nd))
        update, carry = rule(x, x, rule.init_carry(x))
        assert update.shape == x.shape
        hidden = carry.hidden if cell == "lstm" else carry
        assert hidden.shape == (4, *(5,) * nd)

    def test_lstm_follows_its_equations(self):
        rule = RecurrentRule.init(
            3, 4, 2, key=jax.random.PRNGKey(0), step_size=0.0, output_scale=0.2
        )
        keys = jax.random.split(jax.random.PRNGKey(1), 4)
        grad, x = (jax.random.normal(k, (3, 6, 5)) for k in keys[:2])
        carry = gl.ConvLSTMState(
            hidden=jax.random.normal(keys[2], (4, 6, 5)),
            cell=jax.random.normal(keys[3], (4, 6, 5)),
        )
        update, new = rule(grad, x, carry)
        expected, hidden, cell = _reference_lstm_update(rule, grad, x, carry)
        assert jnp.allclose(update, expected, atol=1e-6)
        assert jnp.allclose(new.hidden, hidden, atol=1e-6)
        assert jnp.allclose(new.cell, cell, atol=1e-6)

    @pytest.mark.parametrize("cell", ["lstm", "gru"])
    def test_a_residual_rule_starts_as_gradient_descent(self, cell):
        rule = RecurrentRule.init(
            2, 3, 1, key=jax.random.PRNGKey(0), cell=cell, step_size=0.25
        )
        grad = jax.random.normal(jax.random.PRNGKey(1), (2, 9))
        update, _ = rule(grad, grad, rule.init_carry(grad))
        assert jnp.allclose(update, -0.25 * grad)

    def test_the_default_rule_starts_with_a_random_readout(self):
        rule = RecurrentRule.init(2, 3, 1, key=jax.random.PRNGKey(0))
        assert jnp.any(rule.readout.weight != 0)

    def test_scale_free_gradient_input(self):
        rule = RecurrentRule.init(
            2, 3, 1, key=jax.random.PRNGKey(0), inputs=("grad_rms", "state")
        )
        x = jnp.ones((2, 7))
        small, _ = rule(1e-3 * x, x, rule.init_carry(x))
        large, _ = rule(1e3 * x, x, rule.init_carry(x))
        assert jnp.allclose(small, large, atol=1e-5)
        zero, _ = rule(jnp.zeros_like(x), x, rule.init_carry(x))
        assert jnp.all(jnp.isfinite(zero))

    def test_carry_dtype_follows_the_state(self):
        rule = RecurrentRule.init(2, 3, 1, key=jax.random.PRNGKey(0), cell="gru")
        assert rule.init_carry(jnp.zeros((2, 4), jnp.float16)).dtype == jnp.float16

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"cell": "rnn"}, "cell"),
            ({"inputs": ()}, "inputs"),
            ({"inputs": ("grad", "grad")}, "inputs"),
            ({"inputs": ("hessian",)}, "inputs"),
        ],
    )
    def test_bad_arguments_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            RecurrentRule.init(2, 3, 1, key=jax.random.PRNGKey(0), **kwargs)

    def test_gradients_reach_every_parameter(self):
        rule = RecurrentRule.init(2, 3, 2, key=jax.random.PRNGKey(0))
        x = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 4))

        def loss(r):
            update, _ = r(x, x, r.init_carry(x))
            return jnp.sum(update**2)

        grads = eqx.filter_grad(loss)(rule)
        leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_array))
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
        assert any(jnp.any(leaf != 0) for leaf in jax.tree.leaves(grads.cell))
