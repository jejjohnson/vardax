---
status: draft
version: 0.4.0
---

# Layer 1 — Component Examples

Implementing protocols and composing `eqx.Module` operators.

---

## Implementing `Prior` — Autoencoder

```{code-block} python
:caption: Implements an autoencoder prior g_ae for the learned prior term of the 4DVarNet cost [](#eq-4dvarnet-cost) and checks it against the Prior protocol.
:label: code-design-components-prior
import equinox as eqx
import vardax as vdx
from jaxtyping import Array, Float

# Shapes: T times; N state cells
# Given: enc, dec (eqx.nn.Sequential encoder and decoder)


# user
class ConvAEPrior(eqx.Module):
    """Autoencoder prior g_ae(x) = dec(enc(x))."""

    encoder: eqx.nn.Sequential
    decoder: eqx.nn.Sequential

    def __call__(self, x: Float[Array, "T N"]) -> Float[Array, "T N"]:
        # z = enc(x)
        latent = self.encoder(x)
        # g_ae(x) = dec(z)
        return self.decoder(latent)


# today (vardax)
# Structural conformance, no inheritance needed (runtime-checkable Protocol)
assert isinstance(ConvAEPrior(enc, dec), vdx.Prior)
```

---

## Implementing `ObservationOperator` — Masked identity

Vardax obs operators satisfy `pipekit_cycle.ObservationOperator`
directly (Decision D8). Implement both `__call__` and `linearize`:

```{code-block} python
:caption: Implements the masked-identity operator [](#eq-masked-identity) with a Jacobian linearisation and checks it against the pipekit_cycle protocol.
:label: code-design-components-masked-identity
import equinox as eqx
import lineax as lx
import pipekit_cycle as pc
from jaxtyping import Array, Float

# Shapes: N state cells


# user
class MaskedIdentity(eqx.Module):
    """h(x) = mask ⊙ x."""

    def __call__(
        self, x: Float[Array, " N"], mask: Float[Array, " N"] | None = None
    ) -> Float[Array, " N"]:
        # h(x) = m ⊙ x, or x when no mask is given
        return x * mask if mask is not None else x

    def linearize(self, x: Float[Array, " N"]) -> lx.AbstractLinearOperator:
        # today (lineax)
        # h(x) = ∂H/∂x
        return lx.JacobianLinearOperator(self.__call__, x)  # (N, N) op


# today (pipekit_cycle)
assert isinstance(MaskedIdentity(), pc.ObservationOperator)
```

---

## Implementing `ObservationOperator` — Averaging kernel (D9)

```{code-block} python
:caption: Applies the averaging-kernel operator [](#eq-averaging-kernel) and its tangent-linear adjoint, the pair checked by [](#eq-adjoint-test).
:label: code-design-components-averaging-kernel
import lineax as lx
import vardax as vdx

# Shapes: N levels
# Given: A_matrix (N, N), retrieval_prior μ_ret (N,), weighting_vector w (N,),
#        state x (N,), residual r (N,)

# today (lineax)
# J_x̂, or a gaussx structured operator
kernel_op = lx.MatrixLinearOperator(A_matrix)  # (N, N) op
# today (vardax)
ak = vdx.AveragingKernel(
    kernel_matrix=kernel_op,
    prior_profile=retrieval_prior,
    pressure_weights=weighting_vector,
)

# today (vardax)
# h(x) = J_x̂ (w ⊙ x + (1 − w) ⊙ μ_ret)
y_pred = ak(x)  # (N,) → (N,)

# Tangent-linear operator for incremental 4DVar
# today (vardax)
# H = J_x̂ diag(w)
obs_jacobian = ak.linearize(x)  # (N,) → (N, N) op
# today (lineax)
# Hᵀ
obs_adjoint = obs_jacobian.transpose()  # (N, N) op
# today (lineax)
# Hᵀ r
y_adjoint = obs_adjoint.mv(residual)  # (N,) → (N,)
```

---

## Implementing `ObservationOperator` — Multi-instrument fusion

```{code-block} python
:caption: Builds the multi-instrument operator behind the fusion cost [](#eq-fusion-cost) from per-instrument averaging kernels [](#eq-averaging-kernel).
:label: code-design-components-fusion
import lineax as lx
import pipekit_cycle as pc
import vardax as vdx

# Shapes: N state cells; Mᵢ observations of instrument i
# Given: tropomi_A, tropomi_xa, tropomi_h, tropomi_qa_flag,
#        tropomi_uncertainty (Mᵢ,), state x (N,), batch

# today (vardax)
# hᵢ(x) = J_x̂,ᵢ (wᵢ ⊙ x + (1 − wᵢ) ⊙ μ_ret,ᵢ)
tropomi_ak = vdx.AveragingKernel(
    kernel_matrix=tropomi_A, prior_profile=tropomi_xa, pressure_weights=tropomi_h
)
# today (lineax)
# Σ_ε,ᵢ = diag(σᵢ²)
tropomi_cov = lx.DiagonalLinearOperator(tropomi_uncertainty)  # (Mᵢ, Mᵢ) op
# today (vardax)
# (hᵢ, mᵢ, Σ_ε,ᵢ) for i = TROPOMI
tropomi_spec = vdx.InstrumentSpec(
    obs_op=tropomi_ak,
    mask=tropomi_qa_flag,
    obs_cov_op=tropomi_cov,
    instrument_id="TROPOMI",
)
# today* (vardax)
emit_spec = vdx.InstrumentSpec(...)
# today* (vardax)
ghgsat_spec = vdx.InstrumentSpec(...)

# today (vardax)
registry = vdx.InstrumentRegistry(
    entries={
        "TROPOMI": tropomi_spec,
        "EMIT": emit_spec,
        "GHGSat": ghgsat_spec,
    }
)
# today (vardax)
fusion = vdx.MultiInstrumentFusion(registry=registry)

# Returns dict[instrument_id, predicted_obs]
# today* (vardax; __call__ takes the state only)
# {i: hᵢ(x)}
predictions = fusion(x, batch)  # (N,) → {i: (Mᵢ,)}

# For strict pipekit_cycle.ObservationOperator contexts, use the adapter:
# today (vardax)
# h(x) = [h_TROPOMI(x); h_EMIT(x); h_GHGSat(x)]
fusion_as_op = fusion.to_observation_operator()
# today (pipekit_cycle)
assert isinstance(fusion_as_op, pc.ObservationOperator)
```

---

## Implementing `GradModulator` — an update rule (FourDVarNet only)

```{code-block} python
:caption: Implements the learned gradient modulator g_mod of the 4DVarNet update [](#eq-4dvarnet-update) as a ConvLSTM update rule.
:label: code-design-components-grad-mod
import equinox as eqx
import jax.numpy as jnp
import vardax as vdx
from jaxtyping import Array, Float

# Shapes: C channels; G hidden channels; H × W grid
# Given: lstm (a ConvLSTM cell), proj (an eqx.nn.Conv2d from G to C channels)

Carry = tuple[Float[Array, "G H W"], Float[Array, "G H W"]]


# user
class ConvLSTMRule(eqx.Module):
    """g_mod(∇ₓ𝒥, x, h) → (Δx, h′) with a ConvLSTM cell and a projection."""

    conv_lstm: eqx.Module
    output_proj: eqx.nn.Conv2d

    # (c₀ is the zero carry for a state like x)
    def init_carry(self, x: Float[Array, "C H W"]) -> Carry:
        zeros = jnp.zeros((self.output_proj.in_channels, *x.shape[1:]))
        return zeros, zeros

    def __call__(
        self, grad: Float[Array, "C H W"], x: Float[Array, "C H W"], carry: Carry
    ) -> tuple[Float[Array, "C H W"], Carry]:
        hidden, cell = carry
        # (h′, c′) = ConvLSTM(∇ₓ𝒥, (h, c))
        hidden, cell = self.conv_lstm(grad, (hidden, cell))
        # Δx = W h′, which the solver adds: x ← x + Δx
        update = self.output_proj(hidden)
        return update, (hidden, cell)


# today (vardax)
assert isinstance(ConvLSTMRule(lstm, proj), vdx.GradModulator)
# the same rule ships ready-made as vdx.RecurrentRule.init(...)
```

The grad modulator family is `FourDVarNet`-specific. Classical methods
use `optimistix.AbstractMinimiser` for the inner solver instead.

---

## Wrapping a `Minimiser` (classical methods)

```{code-block} python
:caption: Wraps optimistix minimisers for the 3DVar cost [](#eq-3dvar-cost) and passes one to ThreeDVar.
:label: code-design-components-minimiser
import optimistix as optx
import vardax as vdx

# Given: obs_op, background μ_x, prior_cov Σ_x op, obs_cov Σ_ε op

# Pick any optimistix minimiser
# proposed (D6; vdx.Minimiser ships as a Protocol, the wrapper is
#   vdx.OptimistixMinimiser(solver), with no adjoint field)
gn = vdx.Minimiser(
    optx.GaussNewton(rtol=1e-5, atol=1e-5), adjoint=optx.ImplicitAdjoint()
)
# proposed (D6)
bfgs = vdx.Minimiser(optx.BFGS(rtol=1e-5, atol=1e-5))
# proposed (D6)
ncg = vdx.Minimiser(optx.NonlinearCG(rtol=1e-5, atol=1e-5))

# today* (vardax; gn.minimiser and gn.adjoint are proposed)
# x⋆ = argmin 𝒥(x)
model = vdx.ThreeDVar(
    obs_op=obs_op,
    prior_mean=background,
    prior_cov_op=prior_cov,
    obs_cov_op=obs_cov,
    # the underlying optimistix solver
    minimiser=gn.minimiser,
    minimiser_adjoint=gn.adjoint,
)
```

The `Minimiser` wrapper is convenience; you can also pass the
`optimistix.AbstractMinimiser` directly into the model constructor.

---

## Wrapping a somax / plumax forward as a `DynamicalPrior`

```{code-block} python
:caption: Wraps a somax shallow-water forward [](#eq-shallow-water) as a dynamical prior that rolls the state forward [](#eq-rollout).
:label: code-design-components-dynamical-prior
import diffrax as dfx
import somax
import vardax as vdx

# Given: grid, params

# not pinned (somax)
# somax already satisfies pipekit_cycle.ForwardModel
swm = somax.ShallowWaterModel(grid=grid, params=params)

# Wrap as a Prior (integrates n_steps forward)
# today* (vardax; ships as DynamicalPrior(model, params, solver, stepsize, adjoint))
# g_ae(x₀) = f₁₀(x₀)
prior = vdx.DynamicalPrior(
    forward=swm,
    n_steps=10,
    # memory-efficient
    forward_adjoint=dfx.BacksolveAdjoint(),
)
```

For methane / plumax:

```{code-block} python
:caption: Wraps a single-shot plumax Gaussian-plume forward as a dynamical prior, one step of [](#eq-rollout).
:label: code-design-components-plume-prior
import plumax
import vardax as vdx

# Given: met_field

# not pinned (plumax)
plume = plumax.GaussianPlumeForward(met=met_field, dispersion="MO")
# today* (vardax; ships as DynamicalPrior(model, params, solver, stepsize, adjoint))
# single-shot for Tier I: g_ae(x) = f₁(x)
prior = vdx.DynamicalPrior(forward=plume, n_steps=1)
```

---

## Composing components into an `OptimalInterpolation`

```{code-block} python
:caption: Composes a linear operator and a Matérn prior into OptimalInterpolation for the closed-form mean [](#eq-blue-mean) and covariance [](#eq-blue-cov).
:label: code-design-components-oi
import gaussx as gx
import lineax as lx
import vardax as vdx

# Shapes: S windows; N state cells; M observations; D = 2 coordinates
# Given: H_lin_op (M, N) lineax op, background μ_x (N,), coords (N, D),
#        obs_uncertainty (M,), batch

# today (vardax)
# h(x) = H x, must be linear
obs_op = vdx.LinearObs(operator=H_lin_op)
# proposed (gaussx)
# (Σ_x)ᵢⱼ = k_Matérn(sᵢ, sⱼ; ℓ = 10, σ = 0.1)
prior_cov = gx.MaternLinearOperator(  # (N, D) → (N, N) PSD op
    coords, length_scale=10.0, sigma=0.1
)
# today (lineax)
# Σ_ε = diag(σ²)
obs_cov = lx.DiagonalLinearOperator(obs_uncertainty)  # (M,) → (M, M) op

# today (vardax)
model = vdx.OptimalInterpolation(
    obs_op=obs_op,
    prior_mean=background,
    prior_cov_op=prior_cov,
    obs_cov_op=obs_cov,
)

# today (vardax)
# closed form: x⋆ = μ_x + G (y − H μ_x)
analysis = model(batch)  # → (S, N)
# today (vardax)
# closed form: Σ_x|y = (I − G H) Σ_x, with mean and provenance
posterior = model.posterior(batch)  # Posterior(mean (N,), cov (N, N) op)
```

---

## Composing components into a `ThreeDVar`

```{code-block} python
:caption: Composes an averaging kernel [](#eq-averaging-kernel) and Gauss-Newton into ThreeDVar for the cost [](#eq-3dvar-cost).
:label: code-design-components-threedvar
import optimistix as optx
import vardax as vdx

# Shapes: S windows; N levels
# Given: J_x̂ (N, N) lineax op, xa μ_ret (N,), w (N,), background μ_x (N,),
#        prior_cov Σ_x op, obs_cov Σ_ε op, batch

# today (vardax)
# h(x) = J_x̂ (w ⊙ x + (1 − w) ⊙ μ_ret), nonlinear via the w ⊙ x term
obs_op = vdx.AveragingKernel(kernel_matrix=A, prior_profile=xa, pressure_weights=h)

# today* (vardax; optx.GaussNewton is a least-squares solver, not an
#   AbstractMinimiser, so the model rejects it: use optx.BFGS or NonlinearCG)
# 𝒥(x) = ½ ‖x − μ_x‖²_Σ_x⁻¹ + ½ ‖y − h(x)‖²_Σ_ε⁻¹
model = vdx.ThreeDVar(
    obs_op=obs_op,
    prior_mean=background,
    prior_cov_op=prior_cov,
    obs_cov_op=obs_cov,
    minimiser=optx.GaussNewton(rtol=1e-5, atol=1e-5),
    minimiser_adjoint=optx.ImplicitAdjoint(),
)
# today (vardax)
# x⋆ = argmin 𝒥(x)
analysis = model(batch)  # → (S, N)
```

---

## Composing components into an `IncrementalFourDVar`

```{code-block} python
:caption: Composes IncrementalFourDVar for the incremental cost [](#eq-incremental-cost) in control variables [](#eq-cvt) and reads the Gauss-Newton posterior [](#eq-gn-cov).
:label: code-design-components-incremental
import diffrax as dfx
import vardax as vdx

# Shapes: S windows; T times; N state cells
# Given: somax_model, J_x̂ (N, N) lineax op, xa μ_ret (N,), w (N,),
#        background μ_x (N,), prior_cov Σ_x op, obs_cov Σ_ε op, batch

# today (vardax)
# h(x) = J_x̂ (w ⊙ x + (1 − w) ⊙ μ_ret)
obs_op = vdx.AveragingKernel(kernel_matrix=A, prior_profile=xa, pressure_weights=h)

# today (vardax)
# 3 outer relinearisations, 20 CG steps each, in z with x₀ − μ_x = L_x z
model = vdx.IncrementalFourDVar(
    forward=somax_model,
    obs_op=obs_op,
    prior_mean=background,
    prior_cov_op=prior_cov,
    obs_cov_op=obs_cov,
    config=vdx.IncrementalConfig(n_outer=3, n_inner=20, cvt=True),
    forward_adjoint=dfx.BacksolveAdjoint(),
)

# today (vardax)
# x₀⋆ after the last outer iteration
analysis = model(batch)  # → (S, N)
# today (vardax)
# Σ_x|y,GN = 𝐇_GN⁻¹, reusing the Hessian of the last outer iteration
posterior = model.posterior(batch)  # Posterior(mean (N,), cov (N, N) op)
```

---

## Composing components into a `FourDVarNet`

```{code-block} python
:caption: Composes the page's prior and gradient modulator into a FourDVarNet that minimises [](#eq-4dvarnet-cost) by the learned update [](#eq-4dvarnet-update).
:label: code-design-components-fourdvarnet
import vardax as vdx

# Shapes: K = 15 inner steps
# Given: enc, dec, lstm, proj, and the page's ConvAEPrior, MaskedIdentity and
#        ConvLSTMRule

# proposed (D14; ships today as vdx.FourDVarNet1D / vdx.FourDVarNet2D)
# x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾, with (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_mod(∇ₓ𝒥(x⁽ⁱ⁾), x⁽ⁱ⁾, c⁽ⁱ⁾), i = 0 … N_iter − 1
model = vdx.FourDVarNet(
    prior=ConvAEPrior(encoder=enc, decoder=dec),
    obs_op=MaskedIdentity(),
    grad_mod=ConvLSTMRule(lstm, proj),
    # proposed (D4)
    config=vdx.SolverConfig(n_steps=15, alpha=0.2),
    # O(1) memory training
    solver_adjoint=vdx.adjoints.OneStepAdjoint(),
)
```

---

## Posterior adapters

```{code-block} python
:caption: Builds the Laplace posterior [](#eq-laplace-cov) with an adapter, reads the closed-form posteriors [](#eq-blue-cov) and [](#eq-gn-cov) directly, and exports a Gaussian mark likelihood.
:label: code-design-components-posterior-adapters
import vardax as vdx

# Shapes: N state cells
# Given: strong_4dvar, oi, incremental (built as above), batch

# Classical: pair with explicit adapter
# today (vardax)
# x₀⋆ = argmin 𝒥(x₀)
analysis = strong_4dvar(batch)  # → (S, N)
# today* (vardax; the adapter takes one window's analysis, e.g. analysis[0])
# Σ_x|y,Laplace = (Σ_x⁻¹ + Hᵀ Σ_ε⁻¹ H)⁻¹ at x₀⋆
posterior = vdx.LaplaceCovariance()(analysis, strong_4dvar.as_analysis_step(), batch)

# OI / Incremental: direct call, no adapter
# today (vardax)
# Σ_x|y = (I − G H) Σ_x
posterior = oi.posterior(batch)
# today (vardax)
# Σ_x|y,GN = 𝐇_GN⁻¹
posterior = incremental.posterior(batch)

# Export to population model
# today (vardax)
mark_likelihood = vdx.GaussianMarkLikelihood(
    posterior=posterior,
    event_metadata={"event_id": "ev_001", "time": ..., "geometry": ...},
)
# today (vardax)
mark = mark_likelihood.to_dict()
```
