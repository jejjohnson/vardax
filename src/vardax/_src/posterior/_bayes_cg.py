"""BayesCG in the posterior adapters: the error of a truncated covariance solve.

Applying Σ_x|y = Λ_x|y⁻¹ to a vector v solves Λ_x|y w = v. BayesCG
(``gaussx_infer.BayesCGSolver``) returns w ~ 𝒩(w_m, Σ_m), where Σ_m covers the
part of the solve that m capped CG steps did not reach.
"""

from __future__ import annotations

import math

import einx
import gaussx_infer
import jax
import lineax as lx
from jaxtyping import Array, Float, Int

from vardax._src.errors import UnsupportedInputError
from vardax._src.utils.shapes import flatten

from .container import Posterior


#: The CG of the inverses inside the precision when the adapter's solver is
#: BayesCG: the default of ``LaplaceCovariance``.
INNER_SOLVER = lx.CG(atol=1e-6, rtol=1e-6, max_steps=200)


def adapter_solvers(
    solver: lx.AbstractLinearSolver | gaussx_infer.BayesCGSolver,
) -> tuple[lx.AbstractLinearSolver, ...]:
    """The adapters' solvers: one for every inverse, or two with BayesCG.

    A lineax solver applies every lazy inverse, Σ_x⁻¹ and Σ_ε⁻¹ inside the
    precision and Λ_x|y⁻¹ itself, as before. A ``BayesCGSolver`` applies only
    Λ_x|y⁻¹, by its Krylov-prior form (the CG answer after its ``max_steps``);
    Σ_x⁻¹ and Σ_ε⁻¹ keep the default CG, so its budget truncates only the solve
    whose error `bayes_cg_marginals` reports.

    Args:
        solver: A lineax solver or a ``gaussx_infer.BayesCGSolver``.

    Returns:
        ``(solver,)``, or ``(inner_solver, posterior_solver)`` for BayesCG.
    """
    if not isinstance(solver, gaussx_infer.BayesCGSolver):
        return (solver,)
    krylov = gaussx_infer.BayesCGSolver(
        max_steps=solver.max_steps,
        prior="krylov",
        delay=solver.delay,
        rtol=solver.rtol,
        atol=solver.atol,
    )
    return INNER_SOLVER, krylov.as_lineax()


def bayes_cg_marginals(
    posterior: Posterior,
    solver: gaussx_infer.BayesCGSolver,
    *,
    prior_cov: lx.AbstractLinearOperator | None = None,
    indices: Int[Array, " K"] | None = None,
) -> tuple[Float[Array, " K"], Float[Array, " K"]]:
    """Marginal variances of a Gauss–Newton posterior, with BayesCG's error bar.

        Λ wᵢ = uᵢ,   wᵢ ~ 𝒩(w_m,ᵢ, Σ_m,ᵢ)
        σᵢ² = uᵢᵀ Λ⁻¹ uᵢ ~ 𝒩(uᵢᵀ w_m,ᵢ, uᵢᵀ Σ_m,ᵢ uᵢ)

    Λ is the posterior precision Λ_x|y with uᵢ = eᵢ, or, for a linear control
    x = x⋆ + Φ z, the coefficient precision Λ_z|y with uᵢ = Φᵀ eᵢ. Each marginal
    is one BayesCG solve, so a budget of m steps costs m products with Λ per
    entry, and Σ_m,ᵢ never forms a dense matrix.

    Algorithm:
        1. Read Λ from ``posterior.precision``, or, for a linear control, from the
           inverse ``posterior.coefficient_cov``.
        2. For each entry i, form uᵢ and solve Λ wᵢ = uᵢ by BayesCG.
        3. Return uᵢᵀ w_m,ᵢ and uᵢᵀ Σ_m,ᵢ uᵢ.

    Args:
        posterior: A posterior from ``LaplaceCovariance`` or ``GaussNewtonHessian``.
        solver: The ``gaussx_infer.BayesCGSolver`` of the solves.
        prior_cov: Σ₀ for ``prior="given"``, in the space Λ acts on: Σ_x for the
            state precision, Σ_z for a linear control. ``None`` for ``"krylov"``.
        indices: Flat state indices i to evaluate; ``None`` for all.

    Returns:
        Tuple ``(variance, solver_variance)``: the marginal variances uᵢᵀ w_m,ᵢ
        and the variance uᵢᵀ Σ_m,ᵢ uᵢ over each that BayesCG reports, both of
        shape (K,).

    Raises:
        UnsupportedInputError: If the posterior carries neither a precision nor
            an inverse coefficient covariance (``WeakFourDVar``, ensembles).
        ValueError: If ``prior_cov`` does not match ``solver.prior``.

    Examples:
        Σ_x = Σ_ε = H = I gives Λ_x|y = 2 I; two steps reach the answer, ½:

        >>> import jax, jax.numpy as jnp, lineax as lx
        >>> import gaussx_infer, vardax as vdx
        >>> from types import SimpleNamespace
        >>> eye = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((2,), jnp.float32))
        >>> solver = gaussx_infer.BayesCGSolver(max_steps=2, prior="given")
        >>> post = vdx.LaplaceCovariance(
        ...     prior_cov_op=eye, obs_cov_op=eye, solver=solver
        ... )(
        ...     jnp.zeros(2),
        ...     SimpleNamespace(obs_op=vdx.LinearObs(operator=eye)),
        ...     None,
        ... )
        >>> variance, solver_variance = vdx.bayes_cg_marginals(
        ...     post, solver, prior_cov=eye
        ... )
        >>> [round(float(v), 4) for v in variance]
        [0.5, 0.5]
        >>> bool(jnp.all(jnp.abs(solver_variance) < 1e-6))
        True
    """
    precision, basis = _solve_space(posterior)
    size = flatten(posterior.mean).shape[0]
    flat_precision = _flat_operator(precision)
    flat_prior = None if prior_cov is None else _flat_operator(prior_cov)
    chosen = jax.numpy.arange(size) if indices is None else indices

    def marginal(index: Int[Array, ""]) -> tuple[Array, Array]:
        # eᵢ, on the flattened state
        unit = jax.nn.one_hot(index, size, dtype=posterior.mean.dtype)
        # uᵢ = eᵢ, or Φᵀ eᵢ for a linear control
        if basis is None:
            direction = unit
        else:
            state_unit = einx.id("(s...) -> s...", unit, s=posterior.mean.shape)
            direction = flatten(basis.transpose().mv(state_unit))
        # wᵢ ~ 𝒩(w_m,ᵢ, Σ_m,ᵢ)
        solution, _ = gaussx_infer.bayes_cg(
            flat_precision, direction, solver=solver, prior_cov=flat_prior
        )
        # uᵢᵀ w_m,ᵢ and uᵢᵀ Σ_m,ᵢ uᵢ
        return direction @ solution.mean, direction @ solution.cov.mv(direction)

    # one solve at a time: each holds a basis of N × (m + delay) columns
    return jax.lax.map(marginal, chosen)


def _solve_space(
    posterior: Posterior,
) -> tuple[lx.AbstractLinearOperator, lx.AbstractLinearOperator | None]:
    """Λ_x|y with no basis, or Λ_z|y with the basis Φ of a linear control."""
    if posterior.basis is not None and posterior.coefficient_cov is not None:
        original = getattr(posterior.coefficient_cov, "original", None)
        if original is None:
            raise UnsupportedInputError(
                "bayes_cg_marginals needs the coefficient covariance as a lazy "
                "inverse of the coefficient precision."
            )
        return original, posterior.basis
    if posterior.precision is not None:
        return posterior.precision, None
    raise UnsupportedInputError(
        "bayes_cg_marginals needs a posterior from LaplaceCovariance or "
        "GaussNewtonHessian with a precision or a linear control; this one has "
        "neither (a WeakFourDVar or ensemble posterior)."
    )


def _flat_operator(operator: lx.AbstractLinearOperator) -> lx.AbstractLinearOperator:
    """``operator`` on flattened vectors, PSD-tagged, for ``bayes_cg``."""
    shape = operator.in_structure().shape
    if len(shape) == 1:
        if lx.is_positive_semidefinite(operator):
            return operator
        return lx.TaggedLinearOperator(operator, lx.positive_semidefinite_tag)

    def flat_mv(vector: Float[Array, " N"]) -> Float[Array, " N"]:
        # A v, on the state's shape and back
        state = einx.id("(s...) -> s...", vector, s=shape)
        return flatten(operator.mv(state))

    size = math.prod(shape)
    structure = jax.ShapeDtypeStruct((size,), operator.in_structure().dtype)
    return lx.FunctionLinearOperator(flat_mv, structure, lx.positive_semidefinite_tag)
