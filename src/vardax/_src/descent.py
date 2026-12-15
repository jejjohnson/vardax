"""Learned descent: the unrolled inner solver of 4DVarNet, for any cost and any rule.

    (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_θ(∇ₓ𝒥(x⁽ⁱ⁾), x⁽ⁱ⁾, c⁽ⁱ⁾),   x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾

The loop takes one window of any rank; the caller batches it with `jax.vmap`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import optimistix as optx
from argminax.adjoint import KStep
from jaxtyping import Array, Float, Int

from .protocols import GradModulator


class DescentState(eqx.Module):
    """The carry of learned descent: the iterate, the rule's carry and the step.

        (x⁽ⁱ⁾, c⁽ⁱ⁾, i)

    Attributes:
        x: The iterate x⁽ⁱ⁾.
        carry: The rule's carry c⁽ⁱ⁾ (``None`` for gradient descent).
        step: The iteration index i.

    Examples:
        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> rule = vdx.GradientDescent(step_size=0.1)
        >>> x = jnp.zeros((3, 4))
        >>> state = vdx.DescentState(x=x, carry=rule.init_carry(x), step=0)
        >>> state.x.shape, state.carry, state.step
        ((3, 4), None, 0)

        It is a pytree of the iterate, the carry's leaves and the step:

        >>> import jax
        >>> len(jax.tree_util.tree_leaves(state))
        2
    """

    x: Float[Array, "C ..."]
    carry: Any
    step: int | Int[Array, ""]


def descent_step(
    state: DescentState,
    cost: Callable[[Float[Array, "C ..."]], Float[Array, ""]],
    rule: GradModulator,
) -> DescentState:
    """One iteration of learned descent.

        (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_θ(∇ₓ𝒥(x⁽ⁱ⁾), x⁽ⁱ⁾, c⁽ⁱ⁾),   x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾

    Args:
        state: The state (x⁽ⁱ⁾, c⁽ⁱ⁾, i).
        cost: The variational cost 𝒥, a scalar function of one window.
        rule: The update rule g_θ.

    Returns:
        The state (x⁽ⁱ⁺¹⁾, c⁽ⁱ⁺¹⁾, i + 1).

    Examples:
        Gradient descent on ½‖x − 1‖² moves halfway with α = 0.5:

        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> cost = lambda x: 0.5 * jnp.sum((x - 1.0) ** 2)
        >>> rule = vdx.GradientDescent(step_size=0.5)
        >>> state = vdx.DescentState(x=jnp.zeros(2), carry=None, step=0)
        >>> new = vdx.descent_step(state, cost, rule)
        >>> new.x.tolist(), new.step
        ([0.5, 0.5], 1)

        At the minimum the gradient vanishes and the state stays:

        >>> vdx.descent_step(
        ...     vdx.DescentState(jnp.ones(2), None, 0), cost, rule
        ... ).x.tolist()
        [1.0, 1.0]
    """
    # ∇ₓ𝒥(x⁽ⁱ⁾)
    gradient = jax.grad(cost)(state.x)
    # (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_θ(∇ₓ𝒥, x⁽ⁱ⁾, c⁽ⁱ⁾)
    update, carry = rule(gradient, state.x, state.carry)
    # x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾
    return DescentState(x=state.x + update, carry=carry, step=state.step + 1)


def _run(
    state: DescentState,
    cost: Callable[[Float[Array, "C ..."]], Float[Array, ""]],
    rule: GradModulator,
    n_steps: int,
) -> DescentState:
    """``n_steps`` iterations of `descent_step` with ``jax.lax.scan``."""
    if n_steps <= 0:
        return state

    def body(current: DescentState, _: Any) -> tuple[DescentState, Any]:
        return descent_step(current, cost, rule), None

    final, _ = jax.lax.scan(body, state, None, length=n_steps)
    return final


def learned_descent(
    cost: Callable[[Float[Array, "C ..."]], Float[Array, ""]],
    rule: GradModulator,
    x0: Float[Array, "C ..."],
    n_steps: int,
    *,
    adjoint: optx.AbstractAdjoint | None = None,
) -> Float[Array, "C ..."]:
    """Run N_iter iterations of learned descent on one window and return x^(N_iter).

        (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_θ(∇ₓ𝒥(x⁽ⁱ⁾), x⁽ⁱ⁾, c⁽ⁱ⁾),   x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾
        c⁽⁰⁾ = init_carry(x⁽⁰⁾),   i = 0, …, N_iter − 1

    The rule is any [`GradModulator`][vardax.GradModulator]: gradient descent, an
    optax optimiser or a learned recurrent rule. ``adjoint`` selects how gradients
    with respect to θ (and the cost's parameters) flow through the loop.

    Algorithm:
        1. Build the carry c⁽⁰⁾ = ``rule.init_carry(x0)``.
        2. With an ``argminax.adjoint.KStep(k)``, run N_iter − k iterations and stop
           gradients through the iterate and the carry (Bolte et al., 2023).
        3. Run the remaining iterations (all of them for any other adjoint), with
           gradients flowing through every step.

    Args:
        cost: The variational cost 𝒥, a scalar function of one window.
        rule: The update rule g_θ.
        x0: The first iterate x⁽⁰⁾, channels first.
        n_steps: The number of iterations N_iter.
        adjoint: ``None`` or ``optimistix.RecursiveCheckpointAdjoint()`` for
            backprop through every step; ``argminax.adjoint.KStep(k)`` (or
            vardax's `KStepAdjoint`) for gradients through the last k steps only.

    Returns:
        The analysis x^(N_iter), the shape of ``x0``.

    Raises:
        ValueError: If ``adjoint`` is an ``optimistix.ImplicitAdjoint``: a learned
            rule has no fixed point to differentiate.

    Examples:
        Gradient descent and SGD from optax agree:

        >>> import jax.numpy as jnp
        >>> import optax
        >>> import vardax as vdx
        >>> cost = lambda x: jnp.sum((x - 2.0) ** 2)
        >>> x0 = jnp.zeros((2, 3))
        >>> gd = vdx.learned_descent(cost, vdx.GradientDescent(0.1), x0, 50)
        >>> sgd = vdx.learned_descent(cost, vdx.OptaxRule(optax.sgd(0.1)), x0, 50)
        >>> bool(jnp.allclose(gd, sgd)), bool(jnp.allclose(gd, 2.0, atol=1e-3))
        (True, True)

        A learned rule over a batch of 1-D windows, with `vmap`:

        >>> import jax
        >>> rule = vdx.RecurrentRule.init(3, 4, 1, key=jax.random.PRNGKey(0))
        >>> solve = lambda x: vdx.learned_descent(cost, rule, x, 5)
        >>> jax.vmap(solve)(jnp.zeros((2, 3, 8))).shape
        (2, 3, 8)

        Gradients through the last step only:

        >>> from argminax.adjoint import KStep
        >>> loss = lambda r: vdx.learned_descent(
        ...     cost, r, x0, 5, adjoint=KStep(1)
        ... ).sum()
        >>> grads = jax.grad(loss)(vdx.GradientDescent(jnp.asarray(0.1)))
        >>> grads.step_size.shape
        ()
    """
    if isinstance(adjoint, optx.ImplicitAdjoint):
        msg = (
            "learned_descent has no fixed point for an ImplicitAdjoint; use "
            "RecursiveCheckpointAdjoint or KStep"
        )
        raise ValueError(msg)
    state = DescentState(x=x0, carry=rule.init_carry(x0), step=0)
    live = n_steps
    if isinstance(adjoint, KStep) and n_steps >= 1:
        live = min(max(getattr(adjoint, "k", 1), 1), n_steps)
    warmup = n_steps - live
    if warmup > 0:
        # --- warm-up: N_iter − k steps whose gradients are cut ---
        state = _run(state, cost, rule, warmup)
        state = jax.lax.stop_gradient(state)
    # --- the differentiable steps ---
    return _run(state, cost, rule, live).x
