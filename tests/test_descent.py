"""Tests for learned descent in vardax._src.descent."""

from argminax.adjoint import KStep
import jax
import jax.numpy as jnp
import optax
import optimistix as optx
import pytest

import vardax as vdx
from vardax import (
    DescentState,
    GradientDescent,
    OptaxRule,
    RecurrentRule,
    descent_step,
    learned_descent,
)


def _quadratic(target):
    return lambda x: jnp.sum((x - target) ** 2)


def test_gradient_descent_matches_a_hand_written_loop():
    target = jax.random.normal(jax.random.PRNGKey(0), (3, 5))
    cost = _quadratic(target)
    x = jnp.zeros((3, 5))
    expected = x
    for _ in range(7):
        expected = expected - 0.1 * jax.grad(cost)(expected)
    actual = learned_descent(cost, GradientDescent(0.1), x, 7)
    assert jnp.allclose(actual, expected, atol=1e-6)


def test_sgd_equals_gradient_descent_and_adam_converges():
    target = jnp.full((2, 4), 3.0)
    cost = _quadratic(target)
    x0 = jnp.zeros((2, 4))
    gd = learned_descent(cost, GradientDescent(0.05), x0, 10)
    sgd = learned_descent(cost, OptaxRule(optax.sgd(0.05)), x0, 10)
    assert jnp.allclose(gd, sgd, atol=1e-6)
    adam = learned_descent(cost, OptaxRule(optax.adam(0.3)), x0, 200)
    assert jnp.allclose(adam, target, atol=1e-2)


def test_descent_step_counts_and_moves():
    cost = _quadratic(jnp.ones(3))
    state = DescentState(x=jnp.zeros(3), carry=None, step=0)
    new = descent_step(state, cost, GradientDescent(0.25))
    assert int(new.step) == 1
    assert jnp.allclose(new.x, 0.5)


def test_zero_steps_returns_the_first_iterate():
    x0 = jnp.arange(3.0)
    out = learned_descent(_quadratic(jnp.zeros(3)), GradientDescent(0.1), x0, 0)
    assert jnp.array_equal(out, x0)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_jit_and_vmap_agree_with_a_loop(cell):
    rule = RecurrentRule.init(2, 3, 1, key=jax.random.PRNGKey(0), cell=cell)
    targets = jax.random.normal(jax.random.PRNGKey(1), (3, 2, 6))

    def solve(target):
        return learned_descent(_quadratic(target), rule, jnp.zeros((2, 6)), 4)

    looped = jnp.stack([solve(t) for t in targets])
    batched = jax.jit(jax.vmap(solve))(targets)
    assert jnp.allclose(batched, looped, atol=1e-5)


def test_k_step_keeps_the_value_and_cuts_the_gradient():
    cost = _quadratic(jnp.full(4, 2.0))
    x0 = jnp.zeros(4)

    def run(step_size, adjoint):
        rule = GradientDescent(step_size)
        return learned_descent(cost, rule, x0, 5, adjoint=adjoint).sum()

    alpha = jnp.asarray(0.1)
    full = run(alpha, None)
    last = run(alpha, KStep(1))
    assert jnp.allclose(full, last)
    full_grad = jax.grad(run)(alpha, None)
    last_grad = jax.grad(run)(alpha, KStep(1))
    assert not jnp.allclose(full_grad, last_grad)
    every_grad = jax.grad(run)(alpha, KStep(5))
    assert jnp.allclose(every_grad, full_grad)


def test_the_vardax_k_step_adjoint_is_accepted():
    cost = _quadratic(jnp.ones(2))
    out = learned_descent(
        cost, GradientDescent(0.1), jnp.zeros(2), 3, adjoint=vdx.OneStepAdjoint()
    )
    assert out.shape == (2,)


def test_implicit_adjoint_raises():
    with pytest.raises(ValueError, match="ImplicitAdjoint"):
        learned_descent(
            _quadratic(jnp.ones(2)),
            GradientDescent(0.1),
            jnp.zeros(2),
            3,
            adjoint=optx.ImplicitAdjoint(),
        )


def test_gradient_of_the_analysis_through_a_learned_rule():
    rule = RecurrentRule.init(2, 3, 1, key=jax.random.PRNGKey(0), step_size=0.1)
    target = jnp.ones((2, 5))

    def loss(r):
        analysis = learned_descent(_quadratic(target), r, jnp.zeros((2, 5)), 3)
        return jnp.sum((analysis - target) ** 2)

    import equinox as eqx

    grads = eqx.filter_grad(loss)(rule)
    readout_grad = grads.readout.weight
    assert jnp.all(jnp.isfinite(readout_grad))
    assert jnp.any(readout_grad != 0)


def test_four_dvar_net_takes_any_rule(batch_1d):
    _, n_time, n_space = batch_1d.input.shape
    rule = GradientDescent(0.1)
    model = vdx.FourDVarNet1D(
        state_dim=n_space,
        n_time=n_time,
        latent_dim=4,
        n_solver_steps=3,
        prior_weight=0.0,
        key=jax.random.PRNGKey(0),
        grad_mod=rule,
    )
    out = model(batch_1d)
    # with β_p = 0 the cost is the observation term alone, one window at a time
    for window, (observed, mask) in enumerate(
        zip(batch_1d.input, batch_1d.mask, strict=True)
    ):
        cost = lambda x, y=observed, m=mask: jnp.sum((m * (x - y)) ** 2)
        expected = learned_descent(cost, rule, mask * observed, 3)
        assert jnp.allclose(out[window], expected, atol=1e-6)
