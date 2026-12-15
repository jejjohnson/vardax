"""Fixed-point projection for 4DVarNet: x⁽ⁱ⁺¹⁾ = m ⊙ y + (1 − m) ⊙ g_ae(x⁽ⁱ⁾; θ).

The projection behind the implicit-adjoint path of `FourDVarNet1D`. The learned
inner solver is `learned_descent`, in ``vardax._src.descent``.
"""

from __future__ import annotations

from typing import Any

import jax
from jaxtyping import Array, Float

from ._types import Batch1D


def fp_solver_step_1d(
    x: Float[Array, "B T N"],
    batch: Batch1D,
    prior_fn: Any,
) -> Float[Array, "B T N"]:
    """Perform a single 1-D fixed-point projection step.

        x̂ = g_ae(x; θ)
        x ← m ⊙ y + (1 − m) ⊙ x̂

    Algorithm:
        1. Project the iterate with the prior, x̂ = g_ae(x; θ).
        2. Overwrite observed entries with the data and keep the projection
           elsewhere, m ⊙ y + (1 − m) ⊙ x̂.

    Args:
        x: Current iterate x.
        batch: Observed data batch holding ``input`` (observations y) and ``mask``
            (m).
        prior_fn: Callable ``x -> x̂``, the learned prior g_ae(·; θ) (autoencoder
            forward pass).

    Returns:
        Updated iterate m ⊙ y + (1 − m) ⊙ x̂.

    Examples:
        Observed entries are reinserted, unobserved ones come from the prior:

        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> batch = vdx.Batch1D(
        ...     input=jnp.ones((1, 2, 3)),
        ...     mask=jnp.array([[[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]),
        ... )
        >>> prior = lambda x: 5.0 * jnp.ones_like(x)
        >>> out = vdx.fp_solver_step_1d(jnp.zeros((1, 2, 3)), batch, prior)
        >>> out[0].tolist()
        [[1.0, 5.0, 1.0], [5.0, 5.0, 1.0]]

        A fully observed batch returns the data whatever the prior says:

        >>> full = vdx.Batch1D(input=jnp.ones((1, 2, 3)), mask=jnp.ones((1, 2, 3)))
        >>> bool(
        ...     jnp.all(
        ...         vdx.fp_solver_step_1d(jnp.zeros((1, 2, 3)), full, prior) == 1
        ...     )
        ... )
        True
    """
    # x̂ = g_ae(x; θ)
    reconstruction = prior_fn(x)
    # m ⊙ y
    observed = batch.mask * batch.input
    # (1 − m) ⊙ x̂
    unobserved = (1 - batch.mask) * reconstruction
    # x ← m ⊙ y + (1 − m) ⊙ x̂
    return observed + unobserved


def solve_4dvarnet_1d_fixedpoint(
    batch: Batch1D,
    prior_fn: Any,
    n_fp_steps: int,
) -> Float[Array, "B T N"]:
    """Run ``n_fp_steps`` fixed-point projection steps using ``jax.lax.scan``.

        x⁽ⁱ⁺¹⁾ = m ⊙ y + (1 − m) ⊙ x̂⁽ⁱ⁾,   x̂⁽ⁱ⁾ = g_ae(x⁽ⁱ⁾; θ),   x⁽⁰⁾ = m ⊙ y

    This is the projection used by the implicit-adjoint path.

    Algorithm:
        1. Initialise x⁽⁰⁾ = m ⊙ y.
        2. Scan [`fp_solver_step_1d`][vardax.fp_solver_step_1d] for ``n_fp_steps``
           steps.
        3. Return the final iterate.

    Args:
        batch: Observed data batch (y, m).
        prior_fn: Callable ``x -> x̂``, the learned prior g_ae(·; θ).
        n_fp_steps: Number of fixed-point iterations.

    Returns:
        Final iterate x⁽ⁿ⁾ after ``n_fp_steps`` projections.

    Examples:
        With an identity prior the unobserved entries stay at zero:

        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> batch = vdx.Batch1D(
        ...     input=jnp.ones((1, 2, 3)),
        ...     mask=jnp.array([[[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]),
        ... )
        >>> out = vdx.solve_4dvarnet_1d_fixedpoint(batch, vdx.IdentityPrior(), 4)
        >>> bool(jnp.allclose(out, batch.input * batch.mask))
        True

        Zero steps return the masked input, and a constant prior fills the
        gaps after one step:

        >>> zero = vdx.solve_4dvarnet_1d_fixedpoint(batch, vdx.IdentityPrior(), 0)
        >>> bool(jnp.allclose(zero, batch.input * batch.mask))
        True
        >>> out = vdx.solve_4dvarnet_1d_fixedpoint(batch, lambda x: 2 + 0 * x, 1)
        >>> out[0, 0].tolist()
        [1.0, 2.0, 1.0]
    """
    # x⁽⁰⁾ = m ⊙ y
    initial_state = batch.input * batch.mask

    def scan_fn(iterate: Float[Array, "B T N"], _: None) -> tuple:
        # x⁽ⁱ⁺¹⁾ = m ⊙ y + (1 − m) ⊙ g_ae(x⁽ⁱ⁾; θ)
        new_iterate = fp_solver_step_1d(iterate, batch, prior_fn)
        return new_iterate, None

    final_state, _ = jax.lax.scan(scan_fn, initial_state, None, length=n_fp_steps)
    return final_state
