"""``ModelErrorBasis.ar1``: temporal modes of a stationary AR(1) model error (#316).

(Σ_time)_kl = σ² ρ^|k − l| with ρ = exp(−Δt / τ), and χ Λ χᵀ = Σ_time when every
mode is kept.
"""

from __future__ import annotations

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import pytest

import vardax as vdx


T, SIGMA2 = 6, 2.0


@pytest.fixture
def x64():
    with jax.enable_x64(True):
        yield


def _ar1(n_steps=T, *, timescale=2.0, variance=SIGMA2, n_modes=None, n_space=1):
    return vdx.ModelErrorBasis.ar1(
        n_steps,
        dt=1.0,
        timescale=timescale,
        variance=variance,
        spatial=jnp.eye(n_space),
        spatial_variance=jnp.ones(n_space),
        n_modes=n_modes,
    )


def _temporal_covariance(basis):
    # χ Λ χᵀ
    return basis.temporal @ jnp.diag(basis.temporal_variance) @ basis.temporal.T


def _target(n_steps, rho, variance):
    steps = np.arange(n_steps)
    return variance * rho ** np.abs(np.subtract.outer(steps, steps))


def test_full_basis_is_the_ar1_covariance_and_precision(x64):
    rho = np.exp(-1.0 / 2.0)
    covariance = _temporal_covariance(_ar1())
    np.testing.assert_allclose(covariance, _target(T, rho, SIGMA2), atol=1e-12)
    # its inverse is gaussx's tridiagonal AR(1) precision, marginal precision 1/σ²
    precision = gaussx_linalg.ar1_precision(T, rho, 1.0 / SIGMA2).as_matrix()
    np.testing.assert_allclose(
        jnp.linalg.inv(covariance), precision, rtol=1e-8, atol=1e-8
    )


def test_sample_covariance_of_the_errors_is_rho_to_the_lag(x64):
    """Errors drawn through the whitened control have Cov(η_k, η_l) = σ² ρ^|k−l|."""
    n_draws = 200_000
    basis = _ar1()
    whitened = jax.random.normal(jax.random.key(0), (n_draws, T, 1))
    # η = χ W Φᵀ for each draw, one spatial point: (n_draws, T)
    draws = jax.vmap(basis.errors)(whitened)[..., 0]
    sample = np.cov(np.asarray(draws), rowvar=False)
    # standard error of a sample covariance ≈ σ² √2 / √n ≈ 0.006
    np.testing.assert_allclose(sample, _target(T, np.exp(-0.5), SIGMA2), atol=0.03)


def test_short_timescale_gives_the_white_prior(x64):
    """τ → 0 gives ρ = 0 and Σ_time = σ² I, the white prior."""
    basis = _ar1(timescale=1e-3)  # ρ = exp(−1000), zero in float64
    np.testing.assert_allclose(basis.temporal_variance, SIGMA2, rtol=1e-14)
    np.testing.assert_allclose(
        _temporal_covariance(basis), SIGMA2 * np.eye(T), atol=1e-14
    )


def test_infinite_timescale_gives_one_constant_mode(x64):
    """τ → ∞ gives ρ = 1: one mode, constant, holds all the variance (a bias)."""
    basis = _ar1(timescale=float("inf"), n_modes=1)
    np.testing.assert_allclose(basis.temporal, 1.0 / np.sqrt(T), rtol=1e-12)
    np.testing.assert_allclose(basis.temporal_variance, [T * SIGMA2], rtol=1e-12)
    np.testing.assert_allclose(
        _temporal_covariance(basis), SIGMA2 * np.ones((T, T)), rtol=1e-12
    )


def test_truncation_keeps_the_leading_modes(x64):
    full = _ar1(20, timescale=8.0)
    kept = _ar1(20, timescale=8.0, n_modes=4)
    assert kept.temporal.shape == (20, 4)
    assert kept.coefficient_shape == (4, 1)
    np.testing.assert_allclose(kept.temporal_variance, full.temporal_variance[:4])
    assert bool(jnp.all(jnp.diff(full.temporal_variance) <= 0.0))
    # orthonormal modes
    np.testing.assert_allclose(kept.temporal.T @ kept.temporal, np.eye(4), atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_steps=0),
        dict(n_modes=0),
        dict(n_modes=T + 1),
        dict(timescale=0.0),
        dict(variance=-1.0),
    ],
)
def test_invalid_arguments_are_rejected(kwargs):
    with pytest.raises(vdx.ConfigurationError):
        _ar1(**kwargs)


class _Linear(eqx.Module):
    """x_{t+1} = M x_t."""

    mat: jax.Array

    @property
    def dt(self) -> float:
        return 1.0

    def step(self, state, dt):
        return self.mat @ state


def _psd(matrix):
    return lx.MatrixLinearOperator(jnp.asarray(matrix), lx.positive_semidefinite_tag)


@pytest.mark.slow
def test_ar1_prior_beats_a_white_prior_on_an_ar1_truth(x64):
    """Twin with AR(1) model error: the matching prior gives the smaller error."""
    n_state, n_steps, n_windows = 3, 15, 16
    variance, obs_var, timescale = 0.2, 0.5, 10.0
    transition = jnp.asarray([[0.9, 0.2, 0.0], [-0.1, 0.8, 0.1], [0.0, 0.3, 0.7]])
    truth_prior = _ar1(n_steps, timescale=timescale, variance=variance, n_space=3)
    key_x0, key_eta, key_obs = jax.random.split(jax.random.key(1), 3)
    initial = jax.random.normal(key_x0, (n_windows, n_state))
    whitened = jax.random.normal(key_eta, (n_windows, n_steps, n_state))
    errors = jax.vmap(truth_prior.errors)(whitened)  # (S, T, N)

    def rollout(x0, eta):
        def step(state, increment):
            following = transition @ state + increment
            return following, following

        _, states = jax.lax.scan(step, x0, eta)
        return jnp.concatenate([einx.id("n -> 1 n", x0), states])

    truth = jax.vmap(rollout)(initial, errors)  # (S, T + 1, N)
    noise = jnp.sqrt(obs_var) * jax.random.normal(key_obs, truth.shape)
    window = vdx.Batch1D(input=truth + noise, mask=jnp.ones_like(truth))

    def analysis_rmse(basis):
        model = vdx.WeakFourDVar(
            forward=_Linear(transition),
            obs_op=vdx.MaskedIdentity(),
            prior_mean=jnp.zeros(n_state),
            prior_cov_op=_psd(np.eye(n_state)),
            obs_cov_op=_psd(obs_var * np.eye(n_state)),
            minimiser=optx.BFGS(rtol=1e-10, atol=1e-10),
            cov_solver=lx.Cholesky(),
            max_steps=2000,
            model_err_basis=basis,
        )
        initial_star, coefficients = model(window)
        errors_star = jax.vmap(basis.pattern)(coefficients)
        analysis = jax.vmap(rollout)(initial_star, errors_star)
        return float(jnp.sqrt(jnp.mean((analysis - truth) ** 2)))

    coloured = analysis_rmse(truth_prior)
    # white prior of the same marginal variance: ρ = 0
    white = analysis_rmse(_ar1(n_steps, timescale=1e-3, variance=variance, n_space=3))
    # measured 0.337 against 0.372 (ratio 0.90)
    assert coloured < 0.95 * white
