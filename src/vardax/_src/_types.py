"""Batch containers and ConvLSTM states, the data types shared across vardax.

They are ``eqx.Module``s rather than ``NamedTuple``s, so they carry methods and
compose with ``eqx.filter_jit``, ``eqx.filter_vmap`` and
``eqx.filter_value_and_grad``.
"""

from __future__ import annotations

import equinox as eqx
from jaxtyping import Array, Bool, Float, Int


class Batch1D(eqx.Module):
    """Batch of 1-D spatiotemporal data.

    Holds the observed field y, the observation mask m and, optionally, the
    ground truth x_gt, for samples of a 1-D state over time.

    Attributes:
        input: Observed (masked) field y.
        mask: Binary observation mask m.
        target: Ground-truth field x_gt. Optional; absent in operational use,
            where only observations are available.

    Examples:
        >>> import jax.numpy as jnp, vardax
        >>> batch = vardax.Batch1D(
        ...     input=jnp.zeros((2, 5, 8)), mask=jnp.ones((2, 5, 8))
        ... )
        >>> batch.input.shape, batch.target is None
        ((2, 5, 8), True)

        The batch is a pytree, so it passes through JAX transforms.

        >>> import jax
        >>> len(jax.tree_util.tree_leaves(batch))
        2

        It feeds the cost functions.

        >>> float(
        ...     vardax.variational_cost(batch.input, batch, vardax.IdentityPrior())
        ... )
        0.0
    """

    # 4DVarNet batches are (B, T, N); OI and 3D-Var put (B, M) observations
    # through the same type, so only the batch axis is fixed
    input: Float[Array, " B *sample"]
    mask: Float[Array, " B *sample"]
    target: Float[Array, " B *sample"] | None = None


class Batch2D(eqx.Module):
    """Batch of 2-D spatiotemporal data.

    Holds the observed field y, the observation mask m and, optionally, the
    ground truth x_gt, for samples of a 2-D state over time.

    Attributes:
        input: Observed (masked) field y.
        mask: Binary observation mask m.
        target: Ground-truth field x_gt. Optional.
        first_guess: The field x⁽⁰⁾ that [`FourDVarNet2D`][vardax.FourDVarNet2D]
            starts from, such as a map by optimal interpolation. Optional; without
            it the start is m ⊙ y.

    Examples:
        >>> import jax.numpy as jnp, vardax
        >>> batch = vardax.Batch2D(
        ...     input=jnp.zeros((1, 3, 4, 4)),
        ...     mask=jnp.ones((1, 3, 4, 4)),
        ...     target=jnp.zeros((1, 3, 4, 4)),
        ... )
        >>> batch.input.shape
        (1, 3, 4, 4)

        It feeds the 2-D observation cost.

        >>> float(vardax.obs_cost_2d(batch.input + 1.0, batch.input, batch.mask))
        1.0
    """

    input: Float[Array, "B T H W"]
    mask: Float[Array, "B T H W"]
    target: Float[Array, "B T H W"] | None = None
    first_guess: Float[Array, "B T H W"] | None = None


class Batch2DMultivar(eqx.Module):
    """Batch of 2-D multivariate spatiotemporal data.

    Like [`Batch2D`][vardax.Batch2D] with an extra channel axis for the
    variables.

    Attributes:
        input: Observed (masked) field y.
        mask: Binary observation mask m.
        target: Ground-truth field x_gt. Optional.

    Examples:
        >>> import jax.numpy as jnp, vardax
        >>> batch = vardax.Batch2DMultivar(
        ...     input=jnp.zeros((1, 3, 2, 4, 4)), mask=jnp.ones((1, 3, 2, 4, 4))
        ... )
        >>> batch.mask.shape
        (1, 3, 2, 4, 4)

        The ground truth is optional.

        >>> batch.target is None
        True
    """

    input: Float[Array, "B T C H W"]
    mask: Float[Array, "B T C H W"]
    target: Float[Array, "B T C H W"] | None = None


class PointObsBatch(eqx.Module):
    """Scattered point observations, padded to a fixed count.

        𝒥_o = ½ ∑ᵢ mᵢ (yᵢ − h(x)(sᵢ, tᵢ))² / σᵢ²

    Observation i has coordinates sᵢ, value yᵢ, error standard deviation σᵢ and
    a validity flag mᵢ; the cost is
    [`point_obs_cost`][vardax.point_obs_cost]. Padding rows have ``valid=False``
    and contribute exactly nothing to the cost or its gradient, whatever their
    other fields hold (``NaN`` included).

    Every array field may carry a leading batch axis; the models then return one
    analysis per sample, and without it a single analysis.

    Attributes:
        coords: Coordinates sᵢ, e.g. ``(x,)``, ``(y, x)`` or ``(lon, lat, t)``.
        values: Observed values yᵢ.
        sigma: Per-observation error standard deviations σᵢ.
        valid: Validity flags mᵢ, ``False`` on padding rows.
        time_index: Window step of each observation, for gridded-state models
            (the trajectory state it is compared with). ``None``: every
            observation is at step 0, or, under a ``GridPointObs`` with a
            ``time_axis``, at the time in its coordinates.
        n_times: Number of states in the assimilation window (rollout steps + 1)
            for the 4D-Var models; required with ``time_index``. Static. ``None``
            means 1.

    Examples:
        >>> import jax.numpy as jnp, vardax
        >>> batch = vardax.PointObsBatch(
        ...     coords=jnp.array([[0.5], [2.0], [0.0]]),
        ...     values=jnp.array([1.0, 2.0, 0.0]),
        ...     sigma=jnp.ones(3),
        ...     valid=jnp.array([True, True, False]),
        ...     time_index=jnp.array([0, 3, 0]),
        ...     n_times=4,
        ... )
        >>> batch.values.shape
        (3,)

        Padding rows contribute nothing, even when they hold ``NaN``.

        >>> padded = vardax.PointObsBatch(
        ...     coords=jnp.zeros((2, 1)),
        ...     values=jnp.array([1.0, jnp.nan]),
        ...     sigma=jnp.ones(2),
        ...     valid=jnp.array([True, False]),
        ... )
        >>> int(padded.valid.sum())
        1
    """

    coords: Float[Array, "*batch N_obs D"]
    values: Float[Array, "*batch N_obs"]
    sigma: Float[Array, "*batch N_obs"]
    valid: Bool[Array, "*batch N_obs"]
    time_index: Int[Array, "*batch N_obs"] | None = None
    n_times: int | None = eqx.field(static=True, default=None)
