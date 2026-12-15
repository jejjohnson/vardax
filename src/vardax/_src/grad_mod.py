"""Update rules for learned descent: (Δx, c′) = g_θ(∇ₓ𝒥, x, c), then x ← x + Δx.

Every inner solver of `FourDVarNet` is one rule: gradient descent, any optax
optimiser, or a learned recurrent rule on a ConvLSTM or ConvGRU cell. A rule takes
one window, channels first, `(C, *spatial)`, builds its own carry with `init_carry`,
and
returns the update to add; the caller batches it with `jax.vmap`.
"""

from __future__ import annotations

from typing import Any

import einx
import equinox as eqx
import geonnax.layers as gl
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray


_INPUTS = ("grad", "state", "grad_rms")


class GradientDescent(eqx.Module):
    """Fixed-step gradient descent, the classical inner step of 4DVar.

        Δx = −α ∇ₓ𝒥,   c = ∅

    With an identity prior, `FourDVarNet` on this rule is gradient descent on the
    variational cost, the baseline a learned rule has to beat.

    Attributes:
        step_size: The step size α; an array makes it a trained parameter.

    Examples:
        One step from the gradient:

        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> rule = vdx.GradientDescent(step_size=0.5)
        >>> update, carry = rule(
        ...     jnp.ones(3), jnp.zeros(3), rule.init_carry(jnp.zeros(3))
        ... )
        >>> update.tolist(), carry is None
        ([-0.5, -0.5, -0.5], True)

        A learned step size is an array leaf:

        >>> import equinox as eqx
        >>> learned = vdx.GradientDescent(step_size=jnp.asarray(0.1))
        >>> len(eqx.filter(learned, eqx.is_array).step_size.shape)
        0

        It satisfies the [`GradModulator`][vardax.GradModulator] protocol:

        >>> isinstance(rule, vdx.GradModulator)
        True
    """

    step_size: float | Array

    def init_carry(self, x: Float[Array, "C ..."]) -> None:
        """No carry: gradient descent has no memory.

        Args:
            x: A state like the iterate.

        Returns:
            ``None``.
        """
        return None

    def __call__(
        self,
        grad: Float[Array, "C ..."],
        x: Float[Array, "C ..."],
        carry: None,
    ) -> tuple[Float[Array, "C ..."], Any]:
        """The update Δx = −α ∇ₓ𝒥, and the unchanged carry.

        Args:
            grad: The cost gradient ∇ₓ𝒥.
            x: The iterate x (unused).
            carry: ``None``.

        Returns:
            ``(Δx, None)``.
        """
        # Δx = −α ∇ₓ𝒥
        return -self.step_size * grad, carry


class OptaxRule(eqx.Module):
    """Any optax optimiser as an update rule, a classical baseline in the same loop.

        (Δx, c′) = update(∇ₓ𝒥, c, x),   c⁽⁰⁾ = init(x⁽⁰⁾)

    optax's updates are already the step to add, so `optax.sgd(α)` is
    `GradientDescent(α)` and `optax.adam(η)` is Adam on the variational cost.

    Attributes:
        transform: The optax ``GradientTransformation``.

    Examples:
        SGD equals gradient descent:

        >>> import jax.numpy as jnp
        >>> import optax
        >>> import vardax as vdx
        >>> rule = vdx.OptaxRule(optax.sgd(0.5))
        >>> x = jnp.zeros(3)
        >>> update, _ = rule(jnp.ones(3), x, rule.init_carry(x))
        >>> update.tolist()
        [-0.5, -0.5, -0.5]

        Adam keeps its moments in the carry:

        >>> adam = vdx.OptaxRule(optax.adam(0.1))
        >>> _, state = adam(jnp.ones(3), x, adam.init_carry(x))
        >>> type(state[0]).__name__
        'ScaleByAdamState'
    """

    transform: optax.GradientTransformation = eqx.field(static=True)

    def init_carry(self, x: Float[Array, "C ..."]) -> Any:
        """The optimiser state for a state like ``x``, ``transform.init(x)``.

        Args:
            x: A state like the iterate.

        Returns:
            The optax state.
        """
        return self.transform.init(x)

    def __call__(
        self,
        grad: Float[Array, "C ..."],
        x: Float[Array, "C ..."],
        carry: Any,
    ) -> tuple[Float[Array, "C ..."], Any]:
        """optax's update for the gradient, and the new optimiser state.

        Args:
            grad: The cost gradient ∇ₓ𝒥.
            x: The iterate x, passed as optax's ``params``.
            carry: The optax state.

        Returns:
            ``(Δx, c′)``.
        """
        update, new_carry = self.transform.update(grad, carry, x)
        # optax types its updates as any pytree; for an array iterate it is an array
        return jnp.asarray(update), new_carry


def _stack(first: Array, second: Array) -> Array:
    """[a; b], two fields stacked along the channel axis."""
    return einx.id("a ..., b ... -> (a + b) ...", first, second)


class RecurrentRule(eqx.Module):
    """A learned update rule on a convolutional recurrent cell (ConvLSTM or ConvGRU).

        h′ = cell_θ(φ(∇ₓ𝒥, x), h)
        Δx = −α ∇ₓ𝒥 − s W_out ∗ h′

    with φ the inputs stacked on the channel axis (∇ₓ𝒥 and x by default, and
    ∇ₓ𝒥 / rms(∇ₓ𝒥) on request), h the cell's carry, W_out the readout convolution
    back to the C state channels and s its output scale. The −α ∇ₓ𝒥 term makes a
    residual rule, a learned correction on top of gradient descent; with α = 0 it
    is the ConvLSTM modulator of 4DVarNet (Fablet et al., 2021). With α > 0 the
    readout starts at zero, so the rule starts as gradient descent.

    Attributes:
        cell: The recurrent core, `geonnax.layers.ConvLSTMCell` or `ConvGRUCell`.
        readout: The readout W_out, hidden channels → C.
        step_size: The step size α of the residual term.
        output_scale: The scale s of the learned term.
        inputs: The inputs φ, from ``"grad"``, ``"state"`` and ``"grad_rms"``.

    Examples:
        A ConvLSTM rule on a 2-D window of 3 time steps:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> rule = vdx.RecurrentRule.init(3, 8, 2, key=jax.random.PRNGKey(0))
        >>> x = jnp.ones((3, 6, 5))
        >>> update, carry = rule(x, x, rule.init_carry(x))
        >>> update.shape, carry.hidden.shape
        ((3, 6, 5), (8, 6, 5))

        A residual GRU rule starts as gradient descent:

        >>> gru = vdx.RecurrentRule.init(
        ...     2, 4, 1, key=jax.random.PRNGKey(1), cell="gru", step_size=0.1
        ... )
        >>> grad = jnp.ones((2, 7))
        >>> update, _ = gru(grad, grad, gru.init_carry(grad))
        >>> bool(jnp.allclose(update, -0.1 * grad))
        True

        Batched over windows with `vmap`:

        >>> batch = jnp.ones((4, 3, 6, 5))
        >>> step = lambda g: rule(g, g, rule.init_carry(g))[0]
        >>> jax.vmap(step)(batch).shape
        (4, 3, 6, 5)

    References:
        Fablet, R. et al. (2021), "Learning variational data assimilation models
        and solvers", JAMES 13(10).
        Andrychowicz, M. et al. (2016), "Learning to learn by gradient descent by
        gradient descent", NeurIPS.
    """

    cell: gl.ConvLSTMCell | gl.ConvGRUCell
    readout: eqx.nn.Conv
    step_size: float = eqx.field(static=True)
    output_scale: float = eqx.field(static=True)
    inputs: tuple[str, ...] = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        state_channels: int,
        hidden_channels: int,
        num_spatial_dims: int,
        *,
        key: PRNGKeyArray,
        cell: str = "lstm",
        kernel_size: int = 3,
        step_size: float = 0.0,
        output_scale: float = 1.0,
        inputs: tuple[str, ...] = ("grad", "state"),
        forget_bias: float = 0.0,
    ) -> RecurrentRule:
        """Build a recurrent rule with Equinox's convolution init.

        Args:
            state_channels: The state channels C (time steps or variables).
            hidden_channels: The hidden channels of the cell.
            num_spatial_dims: The number of spatial axes, 1 to 3.
            key: PRNG key for the cell and the readout.
            cell: ``"lstm"`` or ``"gru"``.
            kernel_size: The odd kernel side of every convolution.
            step_size: The step size α of the residual term; with α > 0 the
                readout starts at zero.
            output_scale: The scale s of the learned term.
            inputs: The inputs φ, from ``"grad"``, ``"state"`` and ``"grad_rms"``.
            forget_bias: The initial forget-gate bias of a ConvLSTM cell; 0 keeps
                the plain convolution draw.

        Returns:
            A `RecurrentRule`.

        Raises:
            ValueError: If ``cell`` is not ``"lstm"`` or ``"gru"``, or ``inputs``
                is empty, repeats a name or names an unknown input.
        """
        if cell not in ("lstm", "gru"):
            msg = f"cell must be 'lstm' or 'gru', got {cell!r}"
            raise ValueError(msg)
        if not inputs or len(set(inputs)) != len(inputs) or set(inputs) - set(_INPUTS):
            msg = f"inputs must be distinct names from {_INPUTS}, got {inputs}"
            raise ValueError(msg)
        cell_key, readout_key = jax.random.split(key)
        in_channels = len(inputs) * state_channels
        if cell == "lstm":
            core = gl.ConvLSTMCell.init(
                in_channels,
                hidden_channels,
                num_spatial_dims,
                key=cell_key,
                kernel_size=kernel_size,
                forget_bias=forget_bias,
            )
        else:
            core = gl.ConvGRUCell.init(
                in_channels,
                hidden_channels,
                num_spatial_dims,
                key=cell_key,
                kernel_size=kernel_size,
            )
        readout = eqx.nn.Conv(
            num_spatial_dims=num_spatial_dims,
            in_channels=hidden_channels,
            out_channels=state_channels,
            kernel_size=kernel_size,
            padding="SAME",
            key=readout_key,
        )
        if step_size > 0.0:
            # W_out = 0, so the rule starts as gradient descent
            readout = jax.tree.map(jnp.zeros_like, readout)
        return cls(
            cell=core,
            readout=readout,
            step_size=step_size,
            output_scale=output_scale,
            inputs=tuple(inputs),
        )

    def init_carry(self, x: Float[Array, "C ..."]) -> Any:
        """The zero carry of the cell for a state like ``x``."""
        spatial = x.shape[1:]
        if isinstance(self.cell, gl.ConvLSTMCell):
            return gl.ConvLSTMState.zeros(
                self.cell.hidden_channels, spatial, dtype=x.dtype
            )
        return jnp.zeros((self.cell.hidden_channels, *spatial), dtype=x.dtype)

    def _features(
        self, grad: Float[Array, "C ..."], x: Float[Array, "C ..."]
    ) -> Float[Array, "D ..."]:
        """φ(∇ₓ𝒥, x), the inputs stacked on the channel axis."""
        fields = []
        for name in self.inputs:
            if name == "grad":
                fields.append(grad)
            elif name == "state":
                fields.append(x)
            else:
                # rms(∇ₓ𝒥) = √(mean(∇ₓ𝒥²)), floored so a zero gradient stays finite
                mean_square = einx.mean("[...]", grad * grad)
                rms = jnp.sqrt(jnp.maximum(mean_square, jnp.finfo(grad.dtype).tiny))
                fields.append(grad / rms)
        stacked = fields[0]
        for field in fields[1:]:
            stacked = _stack(stacked, field)
        return stacked

    def __call__(
        self,
        grad: Float[Array, "C ..."],
        x: Float[Array, "C ..."],
        carry: Any,
    ) -> tuple[Float[Array, "C ..."], Any]:
        """One step: (Δx, h′) from the gradient, the iterate and the carry.

        Args:
            grad: The cost gradient ∇ₓ𝒥.
            x: The iterate x.
            carry: The cell's carry h (a `ConvLSTMState` or a hidden field).

        Returns:
            ``(Δx, h′)``.
        """
        features = self._features(grad, x)
        # h′ = cell_θ(φ, h)
        new_carry = self.cell(features, carry)
        hidden = (
            new_carry.hidden if isinstance(new_carry, gl.ConvLSTMState) else new_carry
        )
        # Δx = −α ∇ₓ𝒥 − s W_out ∗ h′
        learned = self.output_scale * self.readout(hidden)
        return -self.step_size * grad - learned, new_carry
