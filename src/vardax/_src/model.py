"""End-to-end 4DVarNet models: learned descent x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾ on 𝒥 = 𝒥_o + β_p 𝒥_p.

A model composes the prior g_ae, the update rule g_θ and `learned_descent` into one
``eqx.Module`` that trains end to end with ``optax`` and ``eqx.filter_value_and_grad``.
The ``solver_adjoint`` constructor slot (an ``optimistix.AbstractAdjoint``) selects how
the solve is differentiated, and ``__call__`` dispatches on its type:

- ``optimistix.RecursiveCheckpointAdjoint()`` unrolls backprop with recursive
  checkpointing (the default).
- ``argminax.adjoint.OneStep()`` follows Bolte et al. 2023, with O(1) memory.
- ``optimistix.ImplicitAdjoint()`` uses the fixed-point projection and the implicit
  function theorem.
"""

from __future__ import annotations

from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jaxtyping import Array, Float, PRNGKeyArray

from ._types import Batch1D, Batch2D
from .descent import learned_descent
from .grad_mod import RecurrentRule
from .priors import BilinAEPrior1D, BilinAEPrior2D
from .protocols import GradModulator, Prior


def _default_adjoint() -> optx.AbstractAdjoint:
    """Default adjoint for the FourDVarNet inner solver."""
    return optx.RecursiveCheckpointAdjoint()


def _solve_windows(
    prior: Any,
    rule: GradModulator,
    inputs: Float[Array, "B T *spatial"],
    mask: Float[Array, "B T *spatial"],
    *,
    n_steps: int,
    prior_weight: float,
    adjoint: optx.AbstractAdjoint,
    first_guess: Float[Array, "B T *spatial"] | None = None,
) -> Float[Array, "B T *spatial"]:
    """Learned descent on 𝒥 = 𝒥_o + β_p 𝒥_p for each window of a batch.

    𝒥_o = ‖m ⊙ (x − y)‖²,   𝒥_p = ‖x − g_ae(x; θ)‖²

    The descent starts from ``first_guess``, or from m ⊙ y without one.
    """
    if first_guess is None:
        # x⁽⁰⁾ = m ⊙ y
        first_guess = mask * inputs

    def solve_one(
        observed: Float[Array, "T ..."],
        weights: Float[Array, "T ..."],
        first: Float[Array, "T ..."],
    ) -> Float[Array, "T ..."]:
        def cost(x: Float[Array, "T ..."]) -> Float[Array, ""]:
            # m ⊙ (x − y)
            obs_residual = weights * (x - observed)
            # 𝒥_o = ‖m ⊙ (x − y)‖²
            obs_cost = jnp.sum(obs_residual**2)
            # x̂ = g_ae(x; θ), on a batch of one window
            batched = einx.id("... -> 1 ...", x)
            reconstruction = einx.id("1 ... -> ...", prior(batched))
            # 𝒥_p = ‖x − x̂‖²
            prior_cost = jnp.sum((x - reconstruction) ** 2)
            # 𝒥 = 𝒥_o + β_p 𝒥_p
            return obs_cost + prior_weight * prior_cost

        return learned_descent(cost, rule, first, n_steps, adjoint=adjoint)

    return jax.vmap(solve_one)(inputs, mask, first_guess)


class FourDVarNet1D(eqx.Module):
    """End-to-end 4DVarNet model for 1-D spatiotemporal reconstruction.

        𝒥(x) = 𝒥_o(x) + β_p 𝒥_p(x)
        𝒥_o = ‖m ⊙ (x − y)‖²,   𝒥_p = ‖x − x̂‖²,   x̂ = g_ae(x; θ)
        x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾,   (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_θ(∇ₓ𝒥(x⁽ⁱ⁾), x⁽ⁱ⁾, c⁽ⁱ⁾)

    The model runs N_iter = ``n_solver_steps`` learned-gradient iterations, with the
    differentiation strategy selected by ``solver_adjoint``. The costs are sums of
    squares over all entries, not means.

    Algorithm:
        1. Start each window from the masked observations, x⁽⁰⁾ = m ⊙ y, with the
           carry c⁽⁰⁾ = ``grad_mod.init_carry(x⁽⁰⁾)``.
        2. Run N_iter iterations of [`learned_descent`][vardax.learned_descent]:
           compute ∇ₓ𝒥(x⁽ⁱ⁾), pass it through the rule g_θ and add its update.
        3. Return the final iterates x^(N_iter). An ``argminax.adjoint.KStep``
           keeps gradients through the last k iterations only, and an
           ``ImplicitAdjoint`` runs the fixed-point projection instead.

    Args:
        state_dim: Spatial size of the state, the ``N`` axis.
        n_time: Number of time steps T in a window.
        latent_dim: Dimensionality of the prior's latent code.
        hidden_dim: Number of hidden channels of the default ConvLSTM rule.
        n_solver_steps: Number of solver iterations N_iter to unroll.
        alpha: Output scale of the default ConvLSTM rule, Δx = −α W_out ∗ h′
            (the step size α of the original 4DVarNet update).
        prior_weight: Weight β_p of the prior cost term 𝒥_p.
        solver_adjoint: ``optimistix.AbstractAdjoint`` selecting the
            differentiation strategy. Defaults to
            ``RecursiveCheckpointAdjoint`` (standard backprop). Use
            ``argminax.adjoint.OneStep()`` for O(1)-memory training (Bolte et al.
            2023) or ``ImplicitAdjoint()`` for fixed-point projection.
        key: PRNG key for the prior and the default rule's weights.
        grad_mod: The update rule g_θ, any [`GradModulator`][vardax.GradModulator];
            ``None`` builds the ConvLSTM [`RecurrentRule`][vardax.RecurrentRule].

    Attributes:
        prior: BilinAEPrior1D learned prior g_ae(·; θ).
        grad_mod: The update rule g_θ.

    Examples:
        A tiny model reconstructs a batch with the shape of its input:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> from argminax.adjoint import OneStep
        >>> model = vdx.FourDVarNet1D(
        ...     state_dim=4,
        ...     n_time=3,
        ...     latent_dim=2,
        ...     hidden_dim=3,
        ...     n_solver_steps=2,
        ...     key=jax.random.PRNGKey(0),
        ... )
        >>> batch = vdx.Batch1D(input=jnp.ones((2, 3, 4)), mask=jnp.ones((2, 3, 4)))
        >>> model(batch).shape
        (2, 3, 4)

        Selecting the one-step adjoint changes only the gradient path, not
        the forward value:

        >>> fast = vdx.FourDVarNet1D(
        ...     state_dim=4,
        ...     n_time=3,
        ...     latent_dim=2,
        ...     hidden_dim=3,
        ...     n_solver_steps=2,
        ...     solver_adjoint=OneStep(),
        ...     key=jax.random.PRNGKey(0),
        ... )
        >>> bool(jnp.allclose(fast(batch), model(batch), atol=1e-5))
        True

        Compose it with [`train_step`][vardax.train_step] for one optimiser
        update:

        >>> import optax
        >>> target = vdx.Batch1D(
        ...     input=batch.input, mask=batch.mask, target=jnp.zeros((2, 3, 4))
        ... )
        >>> optimizer = optax.adam(1e-3)
        >>> opt_state = optimizer.init(model)
        >>> model, opt_state, loss = vdx.train_step(
        ...     model, target, optimizer, opt_state
        ... )
        >>> loss.shape
        ()
    """

    n_solver_steps: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    prior_weight: float = eqx.field(static=True)
    solver_adjoint: optx.AbstractAdjoint = eqx.field(static=True)
    prior: BilinAEPrior1D
    grad_mod: GradModulator

    def __init__(
        self,
        state_dim: int,
        n_time: int,
        latent_dim: int = 32,
        hidden_dim: int = 64,
        n_solver_steps: int = 15,
        alpha: float = 0.2,
        prior_weight: float = 1.0,
        solver_adjoint: optx.AbstractAdjoint | None = None,
        *,
        key: PRNGKeyArray,
        grad_mod: GradModulator | None = None,
    ) -> None:
        self.n_solver_steps = n_solver_steps
        self.alpha = alpha
        self.prior_weight = prior_weight
        self.solver_adjoint = solver_adjoint or _default_adjoint()
        key_prior, key_grad = jax.random.split(key)
        self.prior = BilinAEPrior1D(
            state_dim=state_dim,
            latent_dim=latent_dim,
            n_time=n_time,
            key=key_prior,
        )
        if grad_mod is None:
            # the ConvLSTM rule of 4DVarNet: Δx = −α W_out ∗ h′
            grad_mod = RecurrentRule.init(
                n_time, hidden_dim, 1, key=key_grad, output_scale=alpha
            )
        self.grad_mod = grad_mod

    def __call__(self, batch: Batch1D) -> Float[Array, "B T N"]:
        """Run the solver and return the final state estimate.

        Dispatches on ``solver_adjoint`` to pick the differentiation path.

        Args:
            batch: Observed batch (y, m).

        Returns:
            Reconstructed state x^(N_iter) with the shape of ``batch.input``.
        """
        if isinstance(self.solver_adjoint, optx.ImplicitAdjoint):
            return self._call_implicit(batch)
        return _solve_windows(
            self.prior,
            self.grad_mod,
            batch.input,
            batch.mask,
            n_steps=self.n_solver_steps,
            prior_weight=self.prior_weight,
            adjoint=self.solver_adjoint,
        )

    def _call_implicit(self, batch: Batch1D) -> Float[Array, "B T N"]:
        """Solve by fixed-point projection for the implicit adjoint."""
        # The fixed-point projection uses the prior only, so g_θ and α are unused
        # in this mode.
        from .solver import solve_4dvarnet_1d_fixedpoint

        return solve_4dvarnet_1d_fixedpoint(
            batch, self.prior, n_fp_steps=self.n_solver_steps
        )

    def as_analysis_step(self) -> _FourDVarNet1DAnalysisStep:
        """Adapt to ``pipekit_cycle.AnalysisStep``.

        Returns:
            A callable ``(forecast, obs, *, obs_op, obs_err_cov) -> analysis`` that
            masks the non-finite entries of ``obs`` and runs this model on them.

        Examples:
            Non-finite observations become unobserved entries:

            >>> import jax
            >>> import jax.numpy as jnp
            >>> import vardax as vdx
            >>> model = vdx.FourDVarNet1D(
            ...     state_dim=4,
            ...     n_time=3,
            ...     latent_dim=2,
            ...     hidden_dim=3,
            ...     n_solver_steps=1,
            ...     key=jax.random.PRNGKey(0),
            ... )
            >>> step = model.as_analysis_step()
            >>> obs = jnp.ones((1, 3, 4)).at[0, 0, 0].set(jnp.nan)
            >>> step(obs, obs, obs_op=None, obs_err_cov=None).shape
            (1, 3, 4)
        """
        return _FourDVarNet1DAnalysisStep(self)


class _FourDVarNet1DAnalysisStep(eqx.Module):
    """``pipekit_cycle.AnalysisStep`` adapter for ``FourDVarNet1D``."""

    model: FourDVarNet1D

    def __call__(
        self,
        forecast: Float[Array, "B T N"],
        obs: Float[Array, "B T N"],
        *,
        obs_op: Any,  # pipekit_cycle.ObservationOperator
        obs_err_cov: Any,
    ) -> Float[Array, "B T N"]:
        # m = 1 where y is finite and 0 elsewhere, so missing entries are unobserved
        mask = jnp.where(jnp.isfinite(obs), 1.0, 0.0)
        # y with non-finite entries set to 0, which the zero mask then ignores
        obs_clean = jnp.nan_to_num(obs)
        batch = Batch1D(input=obs_clean, mask=mask, target=None)
        return self.model(batch)


class FourDVarNet2D(eqx.Module):
    """End-to-end 4DVarNet model for 2-D spatiotemporal reconstruction.

        𝒥(x) = 𝒥_o(x) + β_p 𝒥_p(x)
        𝒥_o = ‖m ⊙ (x − y)‖²,   𝒥_p = ‖x − x̂‖²,   x̂ = g_ae(x; θ)
        x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾,   (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_θ(∇ₓ𝒥(x⁽ⁱ⁾), x⁽ⁱ⁾, c⁽ⁱ⁾)

    This is the cost and iteration of [`FourDVarNet1D`][vardax.FourDVarNet1D] over
    fields with two spatial axes.

    Algorithm:
        1. Start each window from ``batch.first_guess``, or from the masked
           observations, x⁽⁰⁾ = m ⊙ y, without one, with the carry c⁽⁰⁾ = ``grad_mod.init_carry(x⁽⁰⁾)``.
        2. Run N_iter = ``n_solver_steps`` iterations of
           [`learned_descent`][vardax.learned_descent].
        3. Return the final iterates x^(N_iter). An ``argminax.adjoint.KStep``
           keeps gradients through the last k iterations only.

    Args:
        n_time: Number of time steps T in a window.
        height: Spatial height H.
        width: Spatial width W.
        latent_dim: Dimensionality of the default prior's latent code.
        hidden_dim: Number of hidden channels of the default ConvLSTM rule.
        n_solver_steps: Number of solver iterations N_iter to unroll.
        alpha: Output scale of the default ConvLSTM rule, Δx = −α W_out ∗ h′
            (the step size α of the original 4DVarNet update).
        prior_weight: Weight β_p of the prior cost term 𝒥_p.
        solver_adjoint: ``optimistix.AbstractAdjoint`` selecting the
            differentiation strategy. Defaults to
            ``RecursiveCheckpointAdjoint`` (standard backprop).
            ``ImplicitAdjoint`` is not yet implemented for 2-D models.
        key: PRNG key for the prior and the default rule's weights.
        grad_mod: The update rule g_θ, any [`GradModulator`][vardax.GradModulator];
            ``None`` builds the ConvLSTM [`RecurrentRule`][vardax.RecurrentRule].
        prior: The prior g_ae(·; θ), any [`Prior`][vardax.Prior] on a batch
            ``(B, T, H, W)``; ``None`` builds a dense
            [`BilinAEPrior2D`][vardax.BilinAEPrior2D], whose size grows with
            T × H × W. On large patches give a
            [`ConvAEPrior2D`][vardax.ConvAEPrior2D].

    Attributes:
        prior: The prior g_ae(·; θ).
        grad_mod: The update rule g_θ.

    Examples:
        A tiny model reconstructs a batch with the shape of its input:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> from argminax.adjoint import OneStep
        >>> model = vdx.FourDVarNet2D(
        ...     n_time=3,
        ...     height=4,
        ...     width=5,
        ...     latent_dim=2,
        ...     hidden_dim=3,
        ...     n_solver_steps=2,
        ...     key=jax.random.PRNGKey(0),
        ... )
        >>> batch = vdx.Batch2D(
        ...     input=jnp.ones((1, 3, 4, 5)), mask=jnp.ones((1, 3, 4, 5))
        ... )
        >>> model(batch).shape
        (1, 3, 4, 5)

        Selecting the one-step adjoint changes only the gradient path, not
        the forward value:

        >>> fast = vdx.FourDVarNet2D(
        ...     n_time=3,
        ...     height=4,
        ...     width=5,
        ...     latent_dim=2,
        ...     hidden_dim=3,
        ...     n_solver_steps=2,
        ...     solver_adjoint=OneStep(),
        ...     key=jax.random.PRNGKey(0),
        ... )
        >>> bool(jnp.allclose(fast(batch), model(batch), atol=1e-5))
        True

        A convolutional prior, and a descent that starts from a map:

        >>> prior = vdx.ConvAEPrior2D(
        ...     n_time=3, latent_channels=4, key=jax.random.PRNGKey(1)
        ... )
        >>> model = vdx.FourDVarNet2D(
        ...     n_time=3,
        ...     height=4,
        ...     width=5,
        ...     hidden_dim=3,
        ...     n_solver_steps=2,
        ...     prior=prior,
        ...     key=jax.random.PRNGKey(0),
        ... )
        >>> batch = vdx.Batch2D(
        ...     input=jnp.ones((1, 3, 4, 5)),
        ...     mask=jnp.ones((1, 3, 4, 5)),
        ...     first_guess=jnp.full((1, 3, 4, 5), 0.5),
        ... )
        >>> model(batch).shape
        (1, 3, 4, 5)
    """

    n_solver_steps: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    prior_weight: float = eqx.field(static=True)
    solver_adjoint: optx.AbstractAdjoint = eqx.field(static=True)
    prior: Prior
    grad_mod: GradModulator

    def __init__(
        self,
        n_time: int,
        height: int,
        width: int,
        latent_dim: int = 64,
        hidden_dim: int = 64,
        n_solver_steps: int = 15,
        alpha: float = 0.2,
        prior_weight: float = 1.0,
        solver_adjoint: optx.AbstractAdjoint | None = None,
        *,
        key: PRNGKeyArray,
        grad_mod: GradModulator | None = None,
        prior: Prior | None = None,
    ) -> None:
        self.n_solver_steps = n_solver_steps
        self.alpha = alpha
        self.prior_weight = prior_weight
        self.solver_adjoint = solver_adjoint or _default_adjoint()
        key_prior, key_grad = jax.random.split(key)
        if prior is None:
            prior = BilinAEPrior2D(
                latent_dim=latent_dim,
                n_time=n_time,
                height=height,
                width=width,
                key=key_prior,
            )
        self.prior = prior
        if grad_mod is None:
            # the ConvLSTM rule of 4DVarNet: Δx = −α W_out ∗ h′
            grad_mod = RecurrentRule.init(
                n_time, hidden_dim, 2, key=key_grad, output_scale=alpha
            )
        self.grad_mod = grad_mod

    def __call__(self, batch: Batch2D) -> Float[Array, "B T H W"]:
        """Run the solver and return the final state estimate.

        Dispatches on ``solver_adjoint`` to pick the differentiation path.

        Args:
            batch: Observed batch (y, m), with the first guess x⁽⁰⁾ if there is one.

        Returns:
            Reconstructed state x^(N_iter) with the shape of ``batch.input``.
        """
        if isinstance(self.solver_adjoint, optx.ImplicitAdjoint):
            return self._call_implicit(batch)
        return _solve_windows(
            self.prior,
            self.grad_mod,
            batch.input,
            batch.mask,
            n_steps=self.n_solver_steps,
            prior_weight=self.prior_weight,
            adjoint=self.solver_adjoint,
            first_guess=batch.first_guess,
        )

    def _call_implicit(self, batch: Batch2D) -> Float[Array, "B T H W"]:
        """Reject the implicit adjoint, which 2-D models do not support."""
        raise NotImplementedError(
            "ImplicitAdjoint for FourDVarNet2D is not yet implemented; "
            "use RecursiveCheckpointAdjoint or OneStepAdjoint."
        )

    def as_analysis_step(self) -> _FourDVarNet2DAnalysisStep:
        """Adapt to ``pipekit_cycle.AnalysisStep``.

        Returns:
            A callable ``(forecast, obs, *, obs_op, obs_err_cov) -> analysis`` that
            masks the non-finite entries of ``obs`` and runs this model on them.

        Examples:
            Non-finite observations become unobserved entries:

            >>> import jax
            >>> import jax.numpy as jnp
            >>> import vardax as vdx
            >>> model = vdx.FourDVarNet2D(
            ...     n_time=3,
            ...     height=4,
            ...     width=5,
            ...     latent_dim=2,
            ...     hidden_dim=3,
            ...     n_solver_steps=1,
            ...     key=jax.random.PRNGKey(0),
            ... )
            >>> step = model.as_analysis_step()
            >>> obs = jnp.ones((1, 3, 4, 5)).at[0, 0, 0, 0].set(jnp.nan)
            >>> step(obs, obs, obs_op=None, obs_err_cov=None).shape
            (1, 3, 4, 5)
            >>> bool(
            ...     jnp.all(jnp.isfinite(step(obs, obs, obs_op=None, obs_err_cov=None)))
            ... )
            True
        """
        return _FourDVarNet2DAnalysisStep(self)


class _FourDVarNet2DAnalysisStep(eqx.Module):
    """``pipekit_cycle.AnalysisStep`` adapter for ``FourDVarNet2D``."""

    model: FourDVarNet2D

    def __call__(
        self,
        forecast: Float[Array, "B T H W"],
        obs: Float[Array, "B T H W"],
        *,
        obs_op: Any,
        obs_err_cov: Any,
    ) -> Float[Array, "B T H W"]:
        # m = 1 where y is finite and 0 elsewhere, so missing entries are unobserved
        mask = jnp.where(jnp.isfinite(obs), 1.0, 0.0)
        # y with non-finite entries set to 0, which the zero mask then ignores
        obs_clean = jnp.nan_to_num(obs)
        batch = Batch2D(input=obs_clean, mask=mask, target=None)
        return self.model(batch)
