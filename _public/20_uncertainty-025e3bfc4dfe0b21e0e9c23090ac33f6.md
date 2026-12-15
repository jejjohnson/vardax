---
numbering:
  enumerator: "20.%s"
---

# Uncertainty Quantification

Consolidated from the `mfourdvar` uncertainty notes
(`content/uncertainty/`), which sketched the taxonomy below as an
outline; this chapter fills it in and maps each branch to the vardax
machinery that implements it.

Chapter [13](13_posterior_covariance.md) covers *how* to compute a posterior covariance; this chapter is the map of *what is uncertain in the first place*: where stochasticity enters a variational assimilation system, and which lever addresses which source.

## Three kinds of uncertainty

- **Aleatoric**: irreducible randomness in the measurement process, such as sensor noise, representativeness error and sampling gaps. More data of the same kind does not remove it; it belongs in the likelihood ($\gmat{\Sigma}_\varepsilon$).
- **Epistemic**: reducible ignorance about the system, such as imperfect model physics, unknown parameters and limited training data. More information (observations, better physics, more training) shrinks it; it belongs in priors and posteriors.
- **Intrinsic variability**: chaotic sensitivity of the dynamics itself. Even a perfect model with perfect parameters diverges from truth under infinitesimal initial-condition error; it bounds predictability (forecast horizon) rather than estimation quality.

The mfourdvar notes organise the *loci* of these uncertainties into four groups (data, model, parameters, estimation), which map onto vardax as follows.

## Uncertain data

The likelihood side. Observation error enters the cost through the observation-error covariance $\gmat{\Sigma}_\varepsilon$ of the observation cost [](#eq-obs-cost), and real data also arrive with gaps.

- **Error covariance**: every analysis method takes an `obs_cov_op` ($\gmat{\Sigma}_\varepsilon$ as a `lineax` operator); per-instrument $\gmat{\Sigma}_\varepsilon$ blocks compose through [`MultiInstrumentFusion`](11_observation_operators.md), as in the fusion cost [](#eq-fusion-cost).
- **Gaps and NaNs**: real products encode missing data as `NaN`
  rather than a clean mask; the `nan_to_num` flag of
  [`obs_cost_1d` / `obs_cost_2d`](xref:api#vardax.obs_cost_1d) and the
  NaN-stripping analysis steps keep gradients finite (ported from
  mfourdvar's NaN-safe observation operator).
- **Augmentation and latent inputs**: the mfourdvar notes flag two
  learning-side treatments: perturbing inputs with samples of the
  observation noise during training, and letting an encoder treat the
  clean field as a latent variable behind noisy inputs. In vardax
  these live in the training loop (noise injection via
  `vardax.utils` noise helpers) and in the amortized encoder heads
  (chapter [10](10_amortized_inference.md)) respectively.

## Uncertain model

The dynamics side. A forward model is wrong in ways that range from
"ignore it" to "model it":

- **Deterministic (perfect-model)**: strong-constraint 4DVar [](#eq-strong4dvar-cost) treats $f_t$ as exact; all model error is silently folded into the initial-condition posterior.
- **Additive model error**: weak-constraint 4DVar promotes the per-step error terms $\gvect{\eta}_t \in \mathbb{R}^{D_x}$ of [](#eq-weak-model) to control variables with their own covariance $\gmat{\Sigma}_{\eta,t} \in \mathbb{R}^{D_x \times D_x}$; the dynamical-residual priors ([`DynIncrements`](19_physical_models.md), [](#eq-residual-one-step)) are the functional version of the same idea, with the dynamics as a soft penalty rather than a hard constraint.
- **Fully Bayesian**: placing distributions over the model structure
  itself is out of vardax's scope; the pragmatic surrogate is
  ensembles over model variants, scored through the same analysis
  seams.

## Uncertain parameters

Between data and model sit the parameters $\gvect{\theta} \in \mathbb{R}^{D_\theta}$ (ODE forcings, closure coefficients, neural-prior weights):

- **Deterministic point estimates**: fit $\gvect{\theta}$ by gradient
  descent through the solve
  ([`DynamicalPrior.loss(..., params=θ)`](19_physical_models.md) is
  differentiable in $\gvect{\theta}$).
- **Probabilistic**: the amortized family (chapter
  [10](10_amortized_inference.md)) returns distributions, not points:
  `ConditionalFlowHead` for flow-based posteriors, with the
  reverse-SDE `ScoreDiffusionHead` stubbed for multimodal cases.
- **Approximate Bayesian**: the mfourdvar outline lists dropout and
  deep ensembles. Neither needs library support beyond what exists:
  ensembles are `jax.vmap` over `PRNGKey`s at construction time, and
  their spread feeds the ensemble posterior adapter below.

## Uncertain estimation

The output side: attaching error bars to the analysis itself.

- **Curvature-based**: the posterior adapters of chapter [13](13_posterior_covariance.md), `LaplaceCovariance` [](#eq-laplace-cov) and `GaussNewtonHessian` [](#eq-gn-cov), both matrix-free via `lineax`.
- **Monte Carlo / ensemble**: `EnsembleCovariance` [](#eq-ensemble-cov) estimates the posterior spread from an ensemble of analyses (perturbed observations, perturbed parameters, or both).
- **Amortized**: the heads of chapter
  [10](10_amortized_inference.md) emit $q(\vect{x} \mid \vect{y}; \gvect{\nu})$ directly, with $\vect{x} \in \mathbb{R}^{D_x}$, $\vect{y} \in \mathbb{R}^{D_y}$ and $\gvect{\nu} \in \mathbb{R}^{D_\nu}$.
- **Conformal prediction**: distribution-free calibrated intervals
  wrapped around any point estimator; listed in the mfourdvar outline
  as future work and deliberately left outside vardax (it is a
  post-processing wrapper, not an assimilation component).

## Trust, but verify

Every uncertainty estimate above is an approximation, and the library
treats "is it calibrated?" as a first-class question. The validation
gates of the [six-step cycle](14_six_step_cycle.md) are the
enforcement mechanism:

The toy problem is conjugate Gaussian: $\vect{x} \sim \mathcal{N}(\mathbf{0}, \mat{I})$ in $D_x = 2$ dimensions and $\vect{y} = \vect{x} + \sigma \gvect{\varepsilon}$ with $\gvect{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mat{I})$ and $\sigma = 0.5$, whose exact posterior is $\mathcal{N}(\vect{x}^\star(\vect{y}), s^2 \mat{I})$ with $\vect{x}^\star(\vect{y}) = \vect{y} / (1 + \sigma^2)$ and $s^2 = \sigma^2 / (1 + \sigma^2)$ (the BLUE [](#eq-blue-mean) and [](#eq-blue-cov) with $\mat{H} = \gmat{\Sigma}_x = \mat{I}$ and $\gmat{\Sigma}_\varepsilon = \sigma^2 \mat{I}$, so $D_y = D_x$).

```{code-block} python
:caption: Runs simulation-based calibration, the posterior gate [](#eq-gate-posterior) and the Jacobian gate [](#eq-gate-jacobian) on a conjugate Gaussian toy whose exact posterior is the BLUE [](#eq-blue-mean) and [](#eq-blue-cov).
:label: code-uncertainty-gates
import einx
import jax
import jax.numpy as jnp
import lineax as lx
import vardax as vdx
from jaxtyping import Array, Float, PRNGKeyArray

# Shapes: D_x = 2 state components; N_E = 50 posterior samples; N_runs = 100 runs

key = jax.random.PRNGKey(0)
key_calibration, key_truth, key_noise, key_probe = jax.random.split(key, 4)
noise_std = 0.5
# s² = σ² / (1 + σ²), the conjugate posterior variance
posterior_var = noise_std**2 / (1.0 + noise_std**2)  # → ()


# user
def sample_prior(key: PRNGKeyArray) -> Float[Array, " n"]:
    # x ~ 𝒩(0, I)
    return jax.random.normal(key, (2,))


# user
def simulate_obs(state: Float[Array, " n"], key: PRNGKeyArray) -> Float[Array, " n"]:
    # ε ~ 𝒩(0, I)
    noise = jax.random.normal(key, (2,))
    # σ ε
    scaled_noise = noise_std * noise
    # y = x + σ ε
    return state + scaled_noise


# user
def posterior_mean(obs: Float[Array, " n"]) -> Float[Array, " n"]:
    # x⋆(y) = y / (1 + σ²)
    return obs / (1.0 + noise_std**2)


# user
def sample_posterior(
    obs: Float[Array, " n"], key: PRNGKeyArray, n_samples: int
) -> Float[Array, "s n"]:
    # δ ~ 𝒩(0, I)
    noise = jax.random.normal(key, (n_samples, 2))  # (N_E, D_x)
    # user
    # x⋆(y)
    mean = posterior_mean(obs)  # (D_x,)
    # s = √(s²)
    posterior_std = jnp.sqrt(posterior_var)  # → ()
    # s δ
    scaled_noise = posterior_std * noise  # (N_E, D_x)
    # x⁽ᵉ⁾ = x⋆(y) + s δ⁽ᵉ⁾
    return einx.add("n, s n -> s n", mean, scaled_noise)


# user
def fast_mean_map(obs: Float[Array, " n"]) -> Float[Array, " n"]:
    # x̂_fast(y) = 0.79 y, a slightly wrong posterior-mean map
    return 0.79 * obs


# today (vardax)
# rank of xᵈ among x⁽ᵉ⁾ᵈ, x⁽ᵉ⁾ ~ q(x | y), y ~ p(y | x), x ~ p(x)
ranks = vdx.simulation_based_calibration(  # → (N_runs, D_x)
    sample_posterior,
    sample_prior,
    simulate_obs,
    key=key_calibration,
    n_runs=100,
    n_samples=50,
)
# rank counts in five bins of [0, 50], pooled over the components
rank_counts, _ = jnp.histogram(ranks, bins=5, range=(0, 50))  # (N_runs, D_x) → (5,)
print(rank_counts)

# user
# x ~ 𝒩(0, I), one fresh truth
fresh_truth = sample_prior(key_truth)  # (D_x,)
# user
# y = x + σ ε
obs = simulate_obs(fresh_truth, key_noise)  # (D_x,)
# s² at every component
oracle_variance = jnp.full((2,), posterior_var)  # (D_x,)
# today (lineax)
# Σ_x|y = s² I
oracle_cov = lx.DiagonalLinearOperator(oracle_variance)  # (D_x, D_x) op
# user
# x⋆ = y / (1 + σ²)
oracle_mean = posterior_mean(obs)  # (D_x,)
# today (vardax)
oracle = vdx.Posterior(mean=oracle_mean, cov=oracle_cov)
# a fast mean off by 0.1, below the oracle standard deviation s ≈ 0.45
fast_mean = oracle_mean + 0.1  # (D_x,)
# today (vardax)
fast = vdx.Posterior(mean=fast_mean)
# today (vardax)
# |x̂_fast − x⋆| / s ≤ 1
vdx.assert_posterior_agreement(fast, oracle, tolerance_sigma=1.0)
# today (vardax)
# ‖J_fast v − J_oracle v‖ / ‖J_oracle v‖ < 0.05, J_fast = 0.79 I, J_oracle = 0.8 I
vdx.assert_adjoint_calibrated(fast_mean_map, posterior_mean, obs, key=key_probe)
```

It prints the rank counts `[36. 39. 36. 41. 48.]`, roughly flat for the 200 ranks of 100 runs and two components, and both assertions pass silently.

Run simulation-based calibration before believing any posterior; if
the rank histogram is not uniform, the reported uncertainty is
mis-calibrated regardless of how principled its derivation looked.
