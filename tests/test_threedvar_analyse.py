"""``ThreeDVar.analyse``: the analysis plus the minimiser's diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
import pytest
from argminax.solve import GaussNewtonCG

import vardax as vdx


@pytest.fixture
def x64():
    with jax.enable_x64(True):
        yield


def _model(**extra):
    eye = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((1, 3), jnp.float64))
    return vdx.ThreeDVar(
        obs_op=vdx.MaskedIdentity(),
        prior_mean=jnp.zeros((1, 3)),
        prior_cov_op=eye,
        obs_cov_op=eye,
        **extra,
    )


def _batch(n=2):
    y = jnp.stack([jnp.ones((1, 3)), 2.0 * jnp.ones((1, 3))])[:n]
    return vdx.Batch1D(input=y, mask=jnp.ones_like(y))


@pytest.mark.parametrize(
    "minimiser",
    [
        pytest.param(None, id="optx-default"),
        pytest.param(vdx.OptimistixMinimiser(optx.LBFGS(1e-8, 1e-8)), id="wrapped"),
    ],
)
def test_analysis_matches_call_and_reports(x64, minimiser):
    model = _model(minimiser=minimiser) if minimiser else _model()
    batch = _batch()
    analysis, result = model.analyse(batch)
    assert jnp.array_equal(analysis, model(batch))
    # B = R = I: x* = y / 2 and J(x*) = ¼ ‖y‖²
    assert jnp.allclose(analysis, batch.input / 2, atol=1e-6)
    expected = 0.25 * jnp.sum(batch.input**2, axis=(1, 2))
    assert jnp.allclose(result.cost, expected, rtol=1e-6)
    assert result.num_steps.shape == (2,)
    assert bool(jnp.all(result.num_steps > 0))
    assert bool(jnp.all(result.grad_norm < 1e-5))


def test_step_cap_is_visible(x64):
    minimiser = vdx.OptimistixMinimiser(optx.LBFGS(1e-12, 1e-12), max_steps=1)
    _, result = _model(minimiser=minimiser).analyse(_batch(1))
    assert int(result.num_steps[0]) == 1


def test_parameterized_value_is_the_control(x64):
    basis = vdx.linear_basis(jnp.eye(3)[:, :2], variance=1.0)
    param = vdx.LinearParameterization(basis, background=jnp.zeros((1, 3)))
    analysis, result = _model(parameterization=param).analyse(_batch(1))
    assert result.value.shape == (1, 2)
    assert jnp.allclose(analysis[0, 0, :2], result.value[0], atol=1e-6)
    assert jnp.allclose(analysis[0, 0, 2], 0.0)


def test_point_batch_raises(x64):
    batch = vdx.PointObsBatch(
        coords=jnp.zeros((2, 1)),
        values=jnp.ones(2),
        sigma=jnp.ones(2),
        valid=jnp.ones(2, bool),
    )
    with pytest.raises(TypeError, match="takes a Batch1D"):
        _model().analyse(batch)


# --- the start of the minimiser ---

MINIMISERS = [
    pytest.param(optx.LBFGS(rtol=1e-10, atol=1e-10), id="lbfgs"),
    pytest.param(GaussNewtonCG(rtol=1e-10, atol=1e-10), id="gauss-newton"),
]


def _two_basins(minimiser, prior_cov=None):
    """h(x) = x² and y₁ = 4 under 𝒩(1, Σ_x): minima on both sides of x₁ = 0."""
    eye = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), jnp.float64))
    return vdx.ThreeDVar(
        obs_op=vdx.CallableObs(fn=lambda x: x**2),
        prior_mean=jnp.ones(3),
        prior_cov_op=eye if prior_cov is None else prior_cov,
        obs_cov_op=eye,
        minimiser=minimiser,
        cov_solver=lx.AutoLinearSolver(well_posed=True),
    )


def _one_square(n=1):
    row = jnp.array([[4.0, 0.0, 0.0]])
    return vdx.Batch1D(input=jnp.tile(row, (n, 1)), mask=jnp.tile(row / 4.0, (n, 1)))


@pytest.mark.parametrize("minimiser", MINIMISERS)
def test_a_start_at_the_prior_mean_is_the_default(x64, minimiser):
    model, batch = _two_basins(minimiser), _one_square()
    expected = model.analyse(batch)
    actual = model.analyse(batch, initial=model.prior_mean)
    for got, want in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        assert jnp.array_equal(got, want)
    assert jnp.array_equal(model(batch, initial=model.prior_mean), model(batch))


@pytest.mark.parametrize("minimiser", MINIMISERS)
def test_each_start_finds_its_own_minimum(x64, minimiser):
    """The two minima of ½(x − 1)² + ½(4 − x²)², the roots of 2x³ − 7x − 1."""
    model, batch = _two_basins(minimiser), _one_square(2)
    starts = jnp.array([[1.0, 1.0, 1.0], [-1.9, 1.0, 1.0]])
    analysis, result = model.analyse(batch, initial=starts)
    roots = jnp.sort(jnp.roots(jnp.array([2.0, 0.0, -7.0, -1.0])).real)
    expected = roots[jnp.array([2, 0])]
    cost = 0.5 * (expected - 1.0) ** 2 + 0.5 * (4.0 - expected**2) ** 2
    assert jnp.allclose(analysis[:, 0], expected, atol=1e-7)
    assert jnp.allclose(analysis[:, 1:], 1.0, atol=1e-7)
    assert jnp.allclose(result.cost, cost, rtol=1e-8)


@pytest.mark.parametrize("minimiser", MINIMISERS)
def test_a_convex_cost_forgets_its_start(x64, minimiser):
    model = _model(minimiser=minimiser)
    starts = jnp.stack([jnp.full((1, 3), -7.0), jnp.full((1, 3), 5.0)])
    assert jnp.allclose(
        model(_batch(), initial=starts), _batch().input / 2.0, atol=1e-7
    )


def test_the_whitened_start_is_the_state(x64):
    """The first state Gauss–Newton reads is x₀, through z₀ = L_x⁻¹ (x₀ − μ_x)."""
    root = jnp.array([[2.0, 0.0, 0.0], [0.5, 1.0, 0.0], [-0.3, 0.2, 0.7]])
    covariance = lx.MatrixLinearOperator(root @ root.T, lx.positive_semidefinite_tag)
    model = _two_basins(GaussNewtonCG(rtol=1e-10, atol=1e-10), covariance)
    start = jnp.array([-1.9, 0.3, 2.0])
    seen = []

    def residual(state):
        jax.debug.callback(lambda value: seen.append(value), state)
        return state

    model._solve_least_squares(model.prior_mean, residual, start=start)
    jax.effects_barrier()
    assert any(jnp.allclose(value, start, atol=1e-12) for value in seen)


@pytest.mark.parametrize("minimiser", MINIMISERS)
def test_a_batch_of_starts_agrees_with_a_loop(x64, minimiser):
    model, batch = _two_basins(minimiser), _one_square()
    starts = jnp.array([[1.0, 1.0, 1.0], [-1.9, 0.5, 1.0], [2.5, 1.0, 0.0]])

    def solve(start):
        return model(batch, initial=start)

    looped = jnp.stack([solve(start) for start in starts])
    assert jnp.allclose(jax.jit(jax.vmap(solve))(starts), looped, atol=1e-9)


@pytest.mark.parametrize("minimiser", MINIMISERS)
@pytest.mark.parametrize("sample_axes", [(), (2,)])
def test_a_point_batch_starts_there_too(x64, minimiser, sample_axes):
    eye = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((1, 3), jnp.float64))
    model = vdx.ThreeDVar(
        obs_op=vdx.GridPointObs((jnp.arange(3.0),)),
        prior_mean=jnp.zeros((1, 3)),
        prior_cov_op=eye,
        obs_cov_op=None,
        minimiser=minimiser,
    )
    batch = vdx.PointObsBatch(
        coords=jnp.ones((*sample_axes, 1, 1)),
        values=jnp.ones((*sample_axes, 1)),
        sigma=jnp.ones((*sample_axes, 1)),
        valid=jnp.ones((*sample_axes, 1), bool),
    )
    # the middle point is seen once with σ = 1, so x⋆ = ½ there
    expected = jnp.broadcast_to(jnp.array([[0.0, 0.5, 0.0]]), (*sample_axes, 1, 3))
    actual = model(batch, initial=jnp.full((1, 3), 3.0))
    assert jnp.allclose(actual, expected, atol=1e-6)


def test_refuses_a_start_it_cannot_use(x64):
    basis = vdx.linear_basis(jnp.eye(3), variance=1.0)
    param = vdx.LinearParameterization(basis, background=jnp.zeros((1, 3)))
    with pytest.raises(vdx.ConfigurationError, match="init_control"):
        _model(parameterization=param).analyse(_batch(), initial=jnp.zeros((1, 3)))
    with pytest.raises(vdx.ShapeError, match="initial"):
        _model()(_batch(), initial=jnp.zeros((3, 1, 3)))
