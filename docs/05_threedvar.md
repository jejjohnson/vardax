---
numbering:
  enumerator: "5.%s"
---

# 3DVar (3D Variational)

When the observation operator $h$ is nonlinear, the closed-form OI analysis [](#eq-blue-mean) of chapter 4 no longer applies, because the posterior is no longer Gaussian. 3DVar gives up the closed form, keeps the Gaussian prior, and computes the MAP estimate [](#eq-map) iteratively.

## Cost function

For a Gaussian prior and likelihood the MAP estimate minimises

$$\mathcal{J}(\vect{x}) = \frac{1}{2} \Vert \vect{x} - \gvect{\mu}_x \Vert^2_{\gmat{\Sigma}_x^{-1}} + \frac{1}{2} \Vert \vect{y} - h(\vect{x}) \Vert^2_{\gmat{\Sigma}_\varepsilon^{-1}}$$ (eq-3dvar-cost)

where $\vect{x}, \gvect{\mu}_x \in \mathbb{R}^{D_x}$ are the state and the background state, $\gmat{\Sigma}_x \in \mathbb{R}^{D_x \times D_x}$ the background-error covariance, $\vect{y} \in \mathbb{R}^{D_y}$ the observations, $h$ the observation operator [](#eq-obs-model) and $\gmat{\Sigma}_\varepsilon \in \mathbb{R}^{D_y \times D_y}$ the observation-error covariance. Its gradient is

$$\nabla_{\vect{x}} \mathcal{J}(\vect{x}) = \gmat{\Sigma}_x^{-1} (\vect{x} - \gvect{\mu}_x) - \mat{H}(\vect{x})^\top \gmat{\Sigma}_\varepsilon^{-1} (\vect{y} - h(\vect{x}))$$ (eq-3dvar-grad)

where $\mat{H}(\vect{x}) \in \mathbb{R}^{D_y \times D_x}$ is the Jacobian of $h$ at $\vect{x}$. The Gauss-Newton approximation of the Hessian is

$$\nabla^2_{\vect{x}} \mathcal{J}(\vect{x}) \approx \gmat{\Sigma}_x^{-1} + \mat{H}(\vect{x})^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{H}(\vect{x})$$ (eq-3dvar-gn-hessian)

which drops the second-derivative term of $h$, weighted by $\gmat{\Sigma}_\varepsilon^{-1} (\vect{y} - h(\vect{x}))$. That term is small near the MAP when the residual $\vect{y} - h(\vect{x})$ is small, and without it the Hessian is positive-definite, so CG can solve with it.

## The single time

"3D" refers to the three spatial dimensions of the state; $T = 0$ in the 4D notation of chapter 1, so there are no dynamics, only one observation set and one inversion.

This is the right regime for:

- Snapshot inversions (single satellite overpass, single sounding)
- Static fields (long-term mean, climatology)
- Multi-instrument fusion at a single time
- Methane source attribution from a single overpass (chapter 17)

## Implementation in vardax

The example below has a nonlinear operator $h(\vect{x}) = \exp(\vect{x})$, applied cell by cell, on a grid of $D_x = 8$ cells at a single time, with every cell observed, so $D_y = 8$.
The background is $\gvect{\mu}_x = \mathbf{0}$ with $\gmat{\Sigma}_x = \mat{I}$, the truth $\vect{x}_\text{true}$ is a draw around it, and the observations are $\vect{y} = \exp(\vect{x}_\text{true}) + \gvect{\varepsilon}$ with $\gmat{\Sigma}_\varepsilon = \sigma_\varepsilon^2 \mat{I}$ and $\sigma_\varepsilon = 0.1$.
`ThreeDVar` takes a batch of $S$ samples, each of shape $(T + 1, D_x)$ with $T = 0$ steps.

```{code-block} python
:caption: Minimises the 3DVar cost [](#eq-3dvar-cost) for the nonlinear operator h(x) = exp(x) with ThreeDVar.
:label: code-threedvar-analysis
import einx
import jax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
import vardax as vdx

# Shapes: S = 1 sample; T = 0 steps, so T + 1 = 1 time; D_x = D_y = 8 grid cells

key = jax.random.PRNGKey(0)
key_truth, key_noise = jax.random.split(key)
state_structure = jax.ShapeDtypeStruct((1, 8), jnp.float32)

# today (lineax)
# Σ_x = I
prior_cov = lx.IdentityLinearOperator(state_structure)  # ((T+1) D_x, (T+1) D_x) op
# today (lineax)
# Σ_ε = σ_ε² I, σ_ε = 0.1; tagged PSD so the default CG solve accepts it
obs_cov = lx.TaggedLinearOperator(  # ((T+1) D_y, (T+1) D_y) op
    jnp.float32(0.01) * prior_cov, lx.positive_semidefinite_tag
)
# μ_x = 0
background = jnp.zeros((1, 8))  # (T + 1, D_x)
# 0.3 δ, δ ~ 𝒩(0, I)
perturbation = 0.3 * jax.random.normal(key_truth, (1, 8))  # (T + 1, D_x)
# x_true = μ_x + 0.3 δ
truth = background + perturbation  # (T + 1, D_x)
# σ_ε ε, ε ~ 𝒩(0, I)
noise = 0.1 * jax.random.normal(key_noise, (1, 8))  # (T + 1, D_y)
# h(x_true) = exp(x_true)
clean_obs = jnp.exp(truth)  # (T + 1, D_x) → (T + 1, D_y)
# y = h(x_true) + σ_ε ε
obs = clean_obs + noise  # (T + 1, D_y)

# today (vardax)
# h(x) = exp(x), elementwise
obs_op = vdx.CallableObs(fn=jnp.exp)
# today (vardax)
# 𝒥(x) = ½ ‖x − μ_x‖²_Σ_x⁻¹ + ½ ‖y − h(x)‖²_Σ_ε⁻¹
model = vdx.ThreeDVar(
    obs_op=obs_op,
    prior_mean=background,
    prior_cov_op=prior_cov,
    obs_cov_op=obs_cov,
    minimiser=optx.BFGS(rtol=1e-6, atol=1e-6),
)
# today (vardax)
batch = vdx.Batch1D(
    input=einx.id("t n -> 1 t n", obs),  # (T + 1, D_y) → (S, T + 1, D_y)
    mask=jnp.ones((1, 1, 8)),
)
# x⋆ = argminₓ 𝒥(x)
analysis, result = model.analyse(batch)  # → (S, T + 1, D_x)

# ‖μ_x − x_true‖
background_error = jnp.linalg.norm(background - truth)  # → ()
# ‖x⋆ − x_true‖
analysis_error = jnp.linalg.norm(analysis[0] - truth)  # → ()
print(f"background error {background_error:.2f}, analysis error {analysis_error:.2f}")
print(f"converged {bool(result.converged[0])} in {int(result.num_steps[0])} steps")
```

It prints `background error 0.76, analysis error 0.40` and `converged True in 63 steps`.

The minimiser is any `optimistix.AbstractMinimiser`, or a vardax `Minimiser` such as `OptaxMinimiser`; the choice depends on the cost function's geometry:

| Minimiser | When |
|---|---|
| `optx.BFGS(...)` | General-purpose; no special structure required (the default) |
| `optx.NonlinearCG(...)` | Memory-constrained; many parameters |
| `optx.NelderMead(...)` | Derivative-free; the cost has kinks |

`optx.GaussNewton` and `optx.LevenbergMarquardt` are least-squares solvers, not minimisers, so `ThreeDVar` rejects them; the Gauss-Newton fast path is `IncrementalFourDVar` (chapter 8).

The `minimiser_adjoint` controls how gradients flow through the minimiser if the model is itself differentiated through (e.g., for training hyperparameters of $\gmat{\Sigma}_x$). `ImplicitAdjoint` is the default; it uses the implicit function theorem at the optimum [](#eq-implicit-grad), which gives exact gradients with $O(1)$ memory. The 4DVar models take the same `minimiser=` and `minimiser_adjoint=` slots, and chapter 6 adds a first-order minimiser for large controls.

## Algorithm

Written out, [](#eq-3dvar-cost) is two whitened quadratic forms, one per term, each applied with a CG solve rather than an inverse.
`ThreeDVar` builds the same cost, with the residual masked where observations are missing (the mask here is all ones), and hands it to `optimistix.minimise`.

```{code-block} python
:caption: Writes out the 3DVar cost [](#eq-3dvar-cost) by hand and minimises it with optimistix.
:label: code-threedvar-cost-by-hand
from jaxtyping import Array, Float

# Shapes: T = 0 steps, so T + 1 = 1 time; D_x = D_y = 8 grid cells

# today (lineax)
cov_solver = lx.CG(atol=1e-6, rtol=1e-6)


# user
def threedvar_cost(
    state: Float[Array, "t n"], obs: Float[Array, "t n"]
) -> Float[Array, ""]:
    # δx = x − μ_x
    increment = state - background  # (T + 1, D_x)
    # today (lineax)
    # Σ_x⁻¹ δx
    prior_solve = lx.linear_solve(prior_cov, increment, solver=cov_solver)
    # ½ δxᵀ Σ_x⁻¹ δx
    background_term = 0.5 * einx.dot("t n, t n ->", increment, prior_solve.value)
    # today (vardax)
    # h(x)
    predicted = obs_op(state)  # (T + 1, D_x) → (T + 1, D_y)
    # r = y − h(x)
    innovation = obs - predicted  # (T + 1, D_y)
    # today (lineax)
    # Σ_ε⁻¹ r
    obs_solve = lx.linear_solve(obs_cov, innovation, solver=cov_solver)
    # ½ rᵀ Σ_ε⁻¹ r
    obs_term = 0.5 * einx.dot("t n, t n ->", innovation, obs_solve.value)
    # 𝒥(x) = ½ δxᵀ Σ_x⁻¹ δx + ½ rᵀ Σ_ε⁻¹ r
    return background_term + obs_term  # → ()


# today (optimistix)
# x⋆ = argminₓ 𝒥(x), started at μ_x
solution = optx.minimise(
    threedvar_cost,
    optx.BFGS(rtol=1e-6, atol=1e-6),
    background,
    args=obs,
    adjoint=optx.ImplicitAdjoint(),
    max_steps=200,
)
# the hand-written cost reaches the same minimum as ThreeDVar
print(bool(jnp.allclose(solution.value, analysis[0], atol=1e-3)))
```

Convergence is typically tens of iterations for well-conditioned
problems. The optimistix machinery handles step size, line search, and
termination criteria internally.

A nonlinear $h$ can give the cost several minima. `model.analyse(batch, initial=x0)` and `model(batch, initial=x0)` start the minimiser at the state `x0` instead of the background and leave the cost as it is, so solves from several starts can be compared by `result.cost`.

## Linear-Gaussian agreement

When $h$ is linear, the minimum of [](#eq-3dvar-cost) is the BLUE [](#eq-blue-mean), so `ThreeDVar` must agree with `OptimalInterpolation` (the Decision D14 invariant, see [chapter 4](04_oi_blue.md#validation)). The block below checks it with $\mat{H} = \mat{I}$ and the same background and covariances.

```{code-block} python
:caption: Checks that ThreeDVar with H = I reaches the BLUE [](#eq-blue-mean) of OptimalInterpolation.
:label: code-threedvar-linear-agreement
# Shapes: S = 1 sample; T = 0 steps, so T + 1 = 1 time; D_x = D_y = 8 grid cells

# today (vardax)
# 𝒥(x) = ½ ‖x − μ_x‖²_Σ_x⁻¹ + ½ ‖y − x‖²_Σ_ε⁻¹, with H = I
linear_three = vdx.ThreeDVar(
    obs_op=vdx.MaskedIdentity(),
    prior_mean=background,
    prior_cov_op=prior_cov,
    obs_cov_op=obs_cov,
)
# today (vardax)
optimal_interpolation = vdx.OptimalInterpolation(
    obs_op=vdx.MaskedIdentity(),
    prior_mean=background,
    prior_cov_op=prior_cov,
    obs_cov_op=obs_cov,
)
# x⋆ = μ_x + Σ_x Hᵀ (H Σ_x Hᵀ + Σ_ε)⁻¹ (y − H μ_x)
closed_form = optimal_interpolation(batch)  # → (S, T + 1, D_x)
# x⋆ = argminₓ 𝒥(x)
iterative = linear_three(batch)  # → (S, T + 1, D_x)
print(bool(jnp.allclose(closed_form, iterative, atol=1e-3)))
```

## Posterior

Near the MAP the Laplace approximation of chapter 13 gives $p(\vect{x} \mid \vect{y}) \approx \mathcal{N}(\vect{x}; \vect{x}^\star, \gmat{\Sigma}_{x \mid y})$, with $\gmat{\Sigma}_{x \mid y}$ the Laplace covariance [](#eq-laplace-cov), the inverse of the Gauss-Newton Hessian [](#eq-3dvar-gn-hessian) at $\vect{x}^\star$. `ThreeDVar.posterior` runs the analysis and applies `LaplaceCovariance` with the model's $\gmat{\Sigma}_x$ and $\gmat{\Sigma}_\varepsilon$; the covariance stays a lazy operator:

```{code-block} python
:caption: Builds the Laplace posterior covariance [](#eq-laplace-cov) of the 3DVar analysis from the Gauss-Newton Hessian [](#eq-3dvar-gn-hessian).
:label: code-threedvar-posterior
# Shapes: S = 1 sample; T = 0 steps, so T + 1 = 1 time; D_x = 8 grid cells

# today (vardax)
# Σ_x|y = (Σ_x⁻¹ + H(x⋆)ᵀ Σ_ε⁻¹ H(x⋆))⁻¹
posterior = model.posterior(batch)
# 1, a probe vector
probe = jnp.ones((1, 8))  # (T + 1, D_x)
# today (vardax)
# Σ_x|y 1, one matrix-free product
spread = posterior.cov.mv(probe)  # (T + 1, D_x) → (T + 1, D_x)

print(posterior.mean.shape, spread.shape)
```

For strongly nonlinear observation operators the Laplace approximation underestimates uncertainty; `EnsembleCovariance` (via `filterax`) or `AmortizedPosterior` with a flow head calibrate better (chapters 10 and 13).

## When 3DVar is the right answer

Use `ThreeDVar` when $h$ is nonlinear (averaging kernel, RTM, custom retrieval), there is a single time (the regimes listed above), $\gmat{\Sigma}_x$ and $\gmat{\Sigma}_\varepsilon$ are Gaussian, and a Gaussian around the MAP describes the posterior. If any of these fail:

- Linear $h$: `OptimalInterpolation` (chapter 4) gives the same answer with an exact posterior.
- Dynamics: `StrongFourDVar` (chapter 6).
- Multimodal posterior: the ensemble or amortized methods of the posterior section above.

## When the minimiser fails to converge

If the minimiser fails (the cost stops decreasing, or the line search rejects every step), the likely causes are:

- The cost is far from quadratic: switch from `NonlinearCG` to `BFGS`, or relinearise with `IncrementalFourDVar` (chapter 8) for a 4DVar window.
- The prior is too tight (small variance) but biased: widen $\gmat{\Sigma}_x$ or check $\gvect{\mu}_x$ against innovation statistics.
- The observation operator has discontinuities or near-discontinuities (saturated retrievals, mask edges): smooth them in preprocessing or switch to the derivative-free `optimistix.NelderMead`.
- A linear solve inside the cost returns NaN ("A linear solver returned non-finite output"). The cost applies $\gmat{\Sigma}_x^{-1}$ and $\gmat{\Sigma}_\varepsilon^{-1}$ with `lx.CG(atol=1e-6, rtol=1e-6)` by default, which breaks down on an ill-conditioned or tiny covariance (a $\gmat{\Sigma}_\varepsilon$ of $10^{-14} \mat{I}$, say). Pass `cov_solver=lx.AutoLinearSolver(well_posed=True)` (or `lx.Cholesky()`) when the operators can be materialised, or rescale the problem so the covariances are $O(1)$. The 4DVar models take the same `cov_solver=`.

vardax does not retry or fall back automatically, because a failed minimisation is information to diagnose rather than hide. `model.analyse(batch)` returns the analysis together with a `MinimiseResult` per sample: the cost and gradient norm at the minimum, the number of steps taken, and `converged`, the minimiser's own verdict (optimistix's `result == successful`). Read `converged` rather than comparing `num_steps` with `max_steps`: a line search that gives up stops early without converging, and a tolerance can be met on the last allowed step.

## See also

- Chapter 4: `OptimalInterpolation` (linear-$h$ closed form)
- Chapter 6: `StrongFourDVar` (add dynamics)
- Chapter 8: `IncrementalFourDVar` (specialised GN+CG inner loop)
- Chapter 13: posterior covariance (Laplace and beyond)
- Chapter 23: reduced 3DVar, the control in a basis ([](#eq-reduced-3dvar-cost))

## References

- Lorenc, A. C. (1986). *Analysis methods for numerical weather
  prediction.* QJRMS 112(474).
- Talagrand, O. (1997). *Assimilation of observations, an
  introduction.* JMSJ 75(1B).
- Bannister, R. N. (2008). *A review of forecast error covariance
  statistics in atmospheric variational data assimilation.* QJRMS
  134(637).
