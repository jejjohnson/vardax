"""BayesCG in the posterior adapters (jejjohnson/vardax#334).

A ``gaussx_infer.BayesCGSolver`` passed to ``LaplaceCovariance`` or
``GaussNewtonHessian`` applies the lazy inverses by its Krylov-prior form (the CG
answer), and ``bayes_cg_marginals`` reports the variance of each truncated solve.
``IncrementalFourDVar.posterior(increment_solver=...)`` reports the last
increment's Σ_m. Any other solver behaves as before.
"""

from __future__ import annotations

from types import SimpleNamespace

import einx
import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import vardax as vdx


N_STATE, N_OBS = 40, 30


def _linear_gaussian(key):
    """A single-time linear-Gaussian problem: smooth Σ_x, random H, Σ_ε = 0.05 I.

    The jitter keeps cond(Σ_x) small enough for the default CG on Σ_x⁻¹.
    """
    sites = jnp.linspace(0.0, 1.0, N_STATE)
    gap = einx.subtract("a, b -> a b", sites, sites) / 0.05
    prior_cov = jnp.exp(-0.5 * gap**2) + 0.05 * jnp.eye(N_STATE)
    footprint = jr.normal(key, (N_OBS, N_STATE)) / jnp.sqrt(N_STATE)
    obs_cov = 0.05 * jnp.eye(N_OBS)
    # Λ_x|y = Hᵀ Σ_ε⁻¹ H + Σ_x⁻¹
    precision = footprint.T @ jnp.linalg.solve(obs_cov, footprint) + jnp.linalg.inv(
        prior_cov
    )
    model = SimpleNamespace(
        obs_op=vdx.LinearObs(operator=lx.MatrixLinearOperator(footprint))
    )
    prior_op = lx.MatrixLinearOperator(prior_cov, lx.positive_semidefinite_tag)
    obs_op = lx.MatrixLinearOperator(obs_cov, lx.positive_semidefinite_tag)
    return model, prior_op, obs_op, jnp.diag(jnp.linalg.inv(precision))


def _cg_iterate(matrix, vector, steps):
    """Plain CG from zero, ``steps`` steps, in NumPy."""
    matrix, vector = np.asarray(matrix), np.asarray(vector)
    solution = np.zeros_like(vector)
    residual = vector.copy()
    direction = residual.copy()
    for _ in range(steps):
        curvature = direction @ matrix @ direction
        step = residual @ residual / curvature
        solution = solution + step * direction
        new_residual = residual - step * matrix @ direction
        direction = (
            new_residual
            + (new_residual @ new_residual) / (residual @ residual) * direction
        )
        residual = new_residual
    return solution


# ──────────────────────────────────────────────────────────────────────
# Adapters
# ──────────────────────────────────────────────────────────────────────


def test_a_lineax_solver_is_used_as_before(x64):
    model, prior_op, obs_op, _ = _linear_gaussian(jr.key(0))
    solver = lx.CG(atol=1e-6, rtol=1e-6, max_steps=200)
    posterior = vdx.LaplaceCovariance(prior_op, obs_op, solver)(
        jnp.zeros(N_STATE), model, None
    )
    # the lazy inverse of the precision, by the same solver, bit for bit
    expected = gaussx_linalg.inv(
        lx.TaggedLinearOperator(posterior.precision, lx.positive_semidefinite_tag),
        solver=solver,
    )
    probe = jnp.eye(N_STATE)[:4]
    assert jnp.array_equal(
        jax.vmap(posterior.cov.mv)(probe), jax.vmap(expected.mv)(probe)
    )
    assert "solver" not in posterior.provenance
    assert posterior.increment_cov is None


def test_gauss_newton_hessian_without_a_solver_is_unchanged(x64):
    model, prior_op, obs_op, _ = _linear_gaussian(jr.key(1))
    adapter = vdx.GaussNewtonHessian(prior_op, obs_op, n_krylov=60, tol=1e-6)
    posterior = adapter(jnp.zeros(N_STATE), model, None)
    laplace = vdx.LaplaceCovariance(
        prior_op, obs_op, lx.CG(atol=1e-6, rtol=1e-6, max_steps=60)
    )(jnp.zeros(N_STATE), model, None)
    probe = jnp.eye(N_STATE)[:4]
    assert jnp.array_equal(
        jax.vmap(posterior.cov.mv)(probe), jax.vmap(laplace.cov.mv)(probe)
    )
    assert posterior.provenance == {
        "adapter": "GaussNewtonHessian",
        "n_krylov": 60,
        "structure": "single_time",
    }


@pytest.mark.parametrize("adapter", ["laplace", "gauss_newton"])
def test_a_bayes_cg_solver_applies_the_cg_answer(x64, adapter):
    model, prior_op, obs_op, _ = _linear_gaussian(jr.key(2))
    steps = 6
    solver = gaussx_infer.BayesCGSolver(max_steps=steps, rtol=0.0, atol=0.0)
    if adapter == "laplace":
        built = vdx.LaplaceCovariance(prior_op, obs_op, solver)
    else:
        built = vdx.GaussNewtonHessian(prior_op, obs_op, solver=solver)
    posterior = built(jnp.zeros(N_STATE), model, None)
    probe = jnp.eye(N_STATE)[3]
    dense_precision = jax.vmap(posterior.precision.mv)(jnp.eye(N_STATE))
    expected = _cg_iterate(dense_precision, probe, steps)
    # Σ_x⁻¹ inside the precision is CG to 1e-6, so the iterates agree to ~1e-6
    np.testing.assert_allclose(posterior.cov.mv(probe), expected, rtol=1e-4, atol=1e-8)
    assert posterior.provenance["solver"] == "BayesCGSolver"


# ──────────────────────────────────────────────────────────────────────
# bayes_cg_marginals
# ──────────────────────────────────────────────────────────────────────


def test_marginals_reach_the_exact_variances_with_a_full_budget(x64):
    model, prior_op, obs_op, truth = _linear_gaussian(jr.key(3))
    solver = gaussx_infer.BayesCGSolver(max_steps=N_STATE, prior="given")
    posterior = vdx.LaplaceCovariance(prior_op, obs_op, solver)(
        jnp.zeros(N_STATE), model, None
    )
    variance, solver_variance = vdx.bayes_cg_marginals(
        posterior, solver, prior_cov=prior_op, indices=jnp.arange(5)
    )
    # the precision applies Σ_x⁻¹ by CG to 1e-6, so the truth is reached to ~1e-6
    np.testing.assert_allclose(variance, truth[:5], rtol=1e-4)
    assert variance.shape == solver_variance.shape == (5,)
    assert bool(jnp.all(solver_variance >= -1e-10))


def test_marginals_need_a_precision():
    posterior = vdx.Posterior(mean=jnp.zeros(3))
    solver = gaussx_infer.BayesCGSolver(max_steps=3)
    with pytest.raises(vdx.UnsupportedInputError, match="precision"):
        vdx.bayes_cg_marginals(posterior, solver)


def test_marginals_of_a_linear_control_use_the_coefficient_precision(x64):
    window = _incremental_window(n_inner=200, tol=1e-12)
    model, batch = window
    posterior = model.posterior(batch)
    # a whitened control: Λ_z|y with Σ_z = I, and x = x⋆ + L_x z
    assert posterior.basis is not None
    solver = gaussx_infer.BayesCGSolver(max_steps=60, prior="given")
    identity = lx.IdentityLinearOperator(posterior.basis.in_structure())
    variance, _ = vdx.bayes_cg_marginals(
        posterior, solver, prior_cov=identity, indices=jnp.arange(4)
    )
    dense = jax.vmap(posterior.cov.mv)(jnp.eye(posterior.mean.shape[0]))
    np.testing.assert_allclose(variance, jnp.diag(dense)[:4], rtol=1e-6)


@pytest.mark.slow
def test_corrected_marginals_cover_the_truth_where_plain_cg_does_not(x64):
    """Consumer gate: coverage of the exact variances at a 5-step CG budget.

    Over 20 problems × 40 entries, the interval uᵢᵀ w_m ± 2 (uᵢᵀ Σ_m uᵢ)^½ of the
    given prior Σ₀ = Σ_x must cover the exact σᵢ² at least as often as the
    binomial bound of its nominal 95.4 % allows; the plain CG marginals, a point
    with no error bar, must fail the same bound (they are within 0.1 % of σᵢ² in
    under 1 % of the entries).
    """
    steps, seeds, width = 5, 20, 2.0
    nominal = 0.9545
    trials = seeds * N_STATE
    bound = nominal - 3.0 * np.sqrt(nominal * (1 - nominal) / trials)
    solver = gaussx_infer.BayesCGSolver(max_steps=steps, prior="given")
    covered, cg_exact = [], []
    for seed in range(seeds):
        model, prior_op, obs_op, truth = _linear_gaussian(jr.key(100 + seed))
        posterior = vdx.LaplaceCovariance(prior_op, obs_op, solver)(
            jnp.zeros(N_STATE), model, None
        )
        variance, solver_variance = vdx.bayes_cg_marginals(
            posterior, solver, prior_cov=prior_op
        )
        spread = width * jnp.sqrt(jnp.maximum(solver_variance, 0.0))
        covered.append(jnp.abs(variance - truth) <= spread)
        # the plain CG marginals eᵢᵀ Λ⁻¹ eᵢ of the adapter's own covariance
        plain = jnp.diag(jax.vmap(posterior.cov.mv)(jnp.eye(N_STATE)))
        cg_exact.append(jnp.abs(plain - truth) <= 1e-3 * truth)
    coverage = float(jnp.mean(jnp.concatenate(covered)))
    cg_coverage = float(jnp.mean(jnp.concatenate(cg_exact)))
    assert coverage >= bound, (coverage, bound)
    assert cg_coverage < bound, (cg_coverage, bound)


# ──────────────────────────────────────────────────────────────────────
# IncrementalFourDVar: the last increment's Σ_m
# ──────────────────────────────────────────────────────────────────────


class _Static:
    dt = 1.0

    def step(self, x, dt):
        return x


def _incremental_window(n_inner, tol, cvt=True, n_outer=2):
    """A one-time window: smooth Σ_x on 30 cells, every third cell observed."""
    n_cells = 30
    cells = jnp.arange(n_cells, dtype=float)
    gap = jnp.abs(einx.subtract("a, b -> a b", cells, cells)) / 4.0
    # the jitter keeps cond(Σ_x) small enough for the default CG on Σ_x⁻¹
    prior_cov = jnp.exp(-0.5 * gap**2) + 0.05 * jnp.eye(n_cells)
    observed = jnp.eye(n_cells)[::3]
    n_obs = observed.shape[0]
    model = vdx.IncrementalFourDVar(
        forward=_Static(),
        obs_op=vdx.CallableObs(fn=lambda x: observed @ x),
        prior_mean=jnp.zeros(n_cells),
        prior_cov_op=lx.MatrixLinearOperator(prior_cov, lx.positive_semidefinite_tag),
        obs_cov_op=lx.MatrixLinearOperator(
            0.01 * jnp.eye(n_obs), lx.positive_semidefinite_tag
        ),
        solver=_inner_solver(n_inner, tol),
        n_outer=n_outer,
        config=vdx.IncrementalConfig(cvt=cvt),
    )
    obs = jnp.sin(cells[::3] / 4.0)
    window = einx.id("m -> 1 1 m", obs)
    batch = vdx.Batch1D(input=window, mask=jnp.ones((1, 1, n_obs)))
    return model, batch


def _inner_solver(n_inner, tol):
    from argminax.solve import GaussNewtonCG

    return GaussNewtonCG(
        rtol=0.0, atol=0.0, max_cg_steps=n_inner, cg_rtol=tol, cg_atol=tol
    )


def _dense(operator, size):
    return jax.vmap(operator.mv)(jnp.eye(size))


def test_no_increment_solver_reports_nothing(x64):
    model, batch = _incremental_window(n_inner=3, tol=1e-12)
    posterior = model.posterior(batch)
    assert posterior.increment_cov is None


def test_adding_without_a_solver_raises(x64):
    model, batch = _incremental_window(n_inner=3, tol=1e-12)
    with pytest.raises(vdx.ConfigurationError, match="increment_solver"):
        model.posterior(batch, add_increment_cov=True)


@pytest.mark.slow
@pytest.mark.parametrize("cvt", [True, False])
def test_a_truncated_increment_reports_more_than_a_converged_one(x64, cvt):
    solver = gaussx_infer.BayesCGSolver(max_steps=3, rtol=0.0, atol=0.0)
    traces = {}
    for name, n_inner in [("truncated", 3), ("converged", 200)]:
        model, batch = _incremental_window(n_inner=n_inner, tol=1e-12, cvt=cvt)
        if name == "converged":
            solver = gaussx_infer.BayesCGSolver(max_steps=200)
        posterior = model.posterior(batch, increment_solver=solver)
        dense = _dense(posterior.increment_cov, posterior.mean.shape[0])
        np.testing.assert_allclose(dense, dense.T, atol=1e-10)
        assert float(jnp.linalg.eigvalsh(dense).min()) > -1e-10
        traces[name] = float(jnp.trace(dense))
    assert traces["truncated"] > 100.0 * traces["converged"], traces


@pytest.mark.slow
def test_add_increment_cov_adds_it_to_the_covariance(x64):
    model, batch = _incremental_window(n_inner=3, tol=1e-12)
    solver = gaussx_infer.BayesCGSolver(max_steps=3, rtol=0.0, atol=0.0)
    reported = model.posterior(batch, increment_solver=solver)
    added = model.posterior(batch, increment_solver=solver, add_increment_cov=True)
    probe = jnp.eye(reported.mean.shape[0])[:3]
    expected = jax.vmap(reported.cov.mv)(probe) + jax.vmap(reported.increment_cov.mv)(
        probe
    )
    np.testing.assert_allclose(jax.vmap(added.cov.mv)(probe), expected, rtol=1e-12)
    assert lx.is_positive_semidefinite(added.cov)


@pytest.mark.slow
@pytest.mark.parametrize("cvt", [True, False])
def test_added_increment_cov_reaches_samples_and_exported_variances(x64, cvt):
    model, batch = _incremental_window(n_inner=3, tol=1e-12, cvt=cvt)
    solver = gaussx_infer.BayesCGSolver(max_steps=3, rtol=0.0, atol=0.0)
    added = model.posterior(batch, increment_solver=solver, add_increment_cov=True)
    # no cached factor or precision of the covariance without Σ_m,x is left
    assert added.basis is None
    assert added.coefficient_cov is None
    assert added.precision is None
    if not cvt:
        # state-space CG on this smooth Σ_x⁻¹ does not reach 1e-6 in 200 steps,
        # with or without the increment, so the dense checks run under the CVT
        return
    dense = _dense(added.cov, added.mean.shape[0])
    exported = vdx.GaussianMarkLikelihood(added).to_dict()["cov_diag"]
    np.testing.assert_allclose(exported, jnp.diag(dense), rtol=1e-8)
    assert added.sample(jr.key(0), 4).shape == (4, added.mean.shape[0])


_FOOTPRINT = np.random.default_rng(0).normal(size=(5, 3))


@jax.custom_vjp
def _reverse_only(x):
    """h(x) = F exp(x), with only a reverse-mode rule."""
    return jnp.asarray(_FOOTPRINT) @ jnp.exp(x)


_reverse_only.defvjp(
    lambda x: (_reverse_only(x), x),
    lambda x, cotangent: ((jnp.asarray(_FOOTPRINT).T @ cotangent) * jnp.exp(x),),
)


def _both_modes(x):
    return jnp.asarray(_FOOTPRINT) @ jnp.exp(x)


def _exp_model(obs_fn, mode, solver=None, n_outer=2, **obs_kwargs):
    def eye(n):
        return lx.IdentityLinearOperator(jax.ShapeDtypeStruct((n,), jnp.float64))

    return vdx.IncrementalFourDVar(
        forward=_Static(),
        obs_op=vdx.CallableObs(fn=obs_fn, **obs_kwargs),
        prior_mean=jnp.zeros(3),
        prior_cov_op=eye(3),
        obs_cov_op=eye(5),
        solver=_inner_solver(2, 1e-14) if solver is None else solver,
        n_outer=n_outer,
        config=vdx.IncrementalConfig(jac=mode, covariance_tol=1e-12),
    )


@pytest.mark.slow
def test_a_reverse_mode_only_model_reports_the_same_increment_cov(x64):
    obs = _both_modes(jnp.full(3, 0.2)) + 0.1
    window = einx.id("m -> 1 1 m", obs)
    batch = vdx.Batch1D(input=window, mask=jnp.ones((1, 1, 5)))
    solver = gaussx_infer.BayesCGSolver(max_steps=2, rtol=0.0, atol=0.0)
    forward = _exp_model(_both_modes, "fwd").posterior(batch, increment_solver=solver)
    reverse = _exp_model(_reverse_only, "bwd", jac="bwd", materialise=True).posterior(
        batch, increment_solver=solver
    )
    np.testing.assert_allclose(
        _dense(reverse.increment_cov, 3),
        _dense(forward.increment_cov, 3),
        rtol=1e-8,
        atol=1e-12,
    )


@pytest.mark.slow
def test_the_replay_stops_where_an_early_stopping_solver_did(x64):
    from argminax.solve import GaussNewtonCG

    obs = 3.0 * (_both_modes(jnp.full(3, 0.2)) + 0.1)
    window = einx.id("m -> 1 1 m", obs)
    batch = vdx.Batch1D(input=window, mask=jnp.ones((1, 1, 5)))
    model = _exp_model(
        _both_modes,
        "fwd",
        solver=GaussNewtonCG(rtol=1e-6, atol=1e-6, max_cg_steps=50),
        n_outer=20,
    )
    residual, whiten_obs = model._window_residuals(
        batch.input[0], batch.mask[0], model.obs_cov_op
    )
    problem, first, _, _ = model._control_problem(residual, whiten_obs)
    steps = int(model._least_squares(problem, first, 20).stats["num_steps"])
    # the solver stops on its outer tolerance, well before 20 increments
    assert steps - 1 < 20
    expected = model._solve_control(problem, first, steps - 2)
    np.testing.assert_array_equal(model._last_increment_start(problem, first), expected)
