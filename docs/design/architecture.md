---
status: draft
version: 0.5.0
---

# vardax — Architecture

## Three-Layer Stack

The three layers of this design (models, components and primitives) are, as built, the rungs of the GeoStack role ladder: the analysis methods and what they hold are models, the minimisers and posterior adapters are strategies, the cost terms are primitives, and the data, observation operators and controls are structures. The latent methods of [D17](decisions.md#d17-latent-da-as-a-first-class-peer-family) (`LatentThreeDVar`, `LatentStrongFourDVar`, `LatentHybridFourDVar`) are a proposal, described in [latent DA](latent_da.md), and are not on the ladder.

```{figure} https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/vardax_roles/vardax_roles-light.svg
:alt: vardax's public names on the GeoStack role ladder: cycles as recipes, every method as an analysis step, solve, train and validation algorithms, the analysis methods and their priors as models, minimisers and uncertainty readers as strategies, cost terms as primitives, and the data, observation operators and controls as structures
:width: 100%
:label: fig-role-ladder

vardax's public names on the role ladder, placed by the role-ladder test. The schematic is kept in [geostack](https://github.com/jejjohnson/geostack/tree/main/docs/images/libraries/vardax_roles) with the stack's other library schematics.
```

The package's areas under `src/vardax/_src/`, grouped by job, and the imports between them:

```{figure} https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/vardax_imports/vardax_imports-light.svg
:alt: vardax's 22 source areas grouped into cards by job, with the libraries each imports and arrows for the imports between cards
:width: 100%
:label: fig-code-map

The code map: which areas import which, and what each builds on. The schematic is kept in [geostack](https://github.com/jejjohnson/geostack/tree/main/docs/images/libraries/vardax_imports) with the stack's other library schematics.
```

What vardax builds on, and the packages that import it:

```{figure} https://raw.githubusercontent.com/jejjohnson/geostack/main/docs/images/libraries/vardax_ecosystem/vardax_ecosystem-light.svg
:alt: Packages that import vardax: plumax through its assim extra and sesmax-core through its da extra; vardax builds on JAX, Equinox, lineax, gaussx, optimistix, optax, argminax, diffrax, integrix, geonnax and pipekit-cycle
:width: 100%
:label: fig-dependencies

vardax's dependents and its foundation. The schematic is kept in [geostack](https://github.com/jejjohnson/geostack/tree/main/docs/images/libraries/vardax_ecosystem) with the stack's other library schematics.
```

## Design Principles

1. **DA hierarchy is horizontal.** Seven peer analysis classes, one
   protocol (`pipekit_cycle.AnalysisStep`). No parent–child relationships
   between methods. (Decision [D14](decisions.md#d14-da-hierarchy-as-horizontal-peer-classes))

2. **Equinox-native.** All components are `eqx.Module` pytrees.
   Compatible with `jax.jit`, `jax.grad`, `eqx.filter_vmap`, and the
   equinox ecosystem (optimistix, lineax, diffrax). (D1)

3. **Protocol satisfaction, not duplication.** Vardax classes directly
   satisfy `pipekit_cycle.ForwardModel`, `ObservationOperator`, and
   `AnalysisStep`. Vardax-specific protocols (`Prior`, `GradModulator`,
   `CostFunction`, `PosteriorAdapter`) exist only where pipekit-cycle
   has no equivalent. (D2, D8)

4. **Adjoints come from upstream.** Gradients through dynamics use
   `diffrax.AbstractAdjoint`; gradients through inner minimisation use
   `optimistix.AbstractAdjoint`. Vardax owns no `grad_mode` enum.
   (Decision [D15](decisions.md#d15-lean-on-optimistix-diffrax-adjoints-not-in-house-grad-modes))

5. **BLUE / OI is a first-class method.** The closed-form linear-Gaussian
   analysis is not folded into 3DVar — it's its own `AnalysisStep` with
   its own fast path. (Decision [D16](decisions.md#d16-blue-oi-as-a-first-class-method))

6. **Dimensional inheritance.** Each method's algorithm is
   dimension-agnostic; `*1D`, `*2D`, `*3D` subclasses set
   dimension-specific defaults. (D3)

7. **Nested module configuration.** Configuration is `eqx.Module` —
   serialisable, JIT-friendly, JaxModelOp-compatible. (D4)

8. **Library, not framework.** Ships `train_step` and `eval_step`;
   `fit()` is example code. Production training composes with
   `pipekit-train`. (D5)

9. **Forward models live elsewhere.** `somax` / `plumax` own the
   physics. L63 / L96 in `_src/utils` are demo utilities. (D7)

10. **Posterior is a first-class output.** Every analysis emits a
    `Posterior` container (mean + cov + samples + provenance) with a
    `GaussianMarkLikelihood` export adapter for downstream population
    models. (D10)

## Target Architecture

### Protocols

```{code-block} python
:caption: Declares the five vardax protocols (prior g_ae, gradient modulator g_mod, cost 𝒥, posterior adapter, minimiser) next to the three re-exported from pipekit-cycle; 𝒥 is the cost of [](#eq-3dvar-cost) and its 4DVar forms, g_mod drives [](#eq-4dvarnet-update).
:label: code-design-architecture-protocols
# vardax/protocols.py; ships today as vardax/_src/protocols.py, re-exported as vdx.*
from typing import Any, Protocol, runtime_checkable

# Re-exports from pipekit-cycle; vardax satisfies these directly.
# today (pipekit_cycle)
from pipekit_cycle import AnalysisStep, ForwardModel, ObservationOperator
from jaxtyping import Array, Float

# Shapes: N = state size
# today (vardax): Posterior
# proposed (D8): Batch, the union of the vardax batch types

# Vardax-specific protocols (no pipekit-cycle equivalent):


# today (vardax)
@runtime_checkable
class Prior(Protocol):
    """g_ae: state → regularised state.

    For Gaussian priors with mean `m` and covariance op Σ_x, g_ae is the
    affine map x ↦ m + L_x(L_x⁻¹(x - m)), i.e. identity. For
    learned autoencoder priors, g_ae is the encode-decode map. For
    dynamical priors, g_ae integrates the forward model n steps.
    """

    # x ↦ g_ae(x)
    def __call__(self, x: Float[Array, " N"]) -> Float[Array, " N"]: ...


# today (vardax)
@runtime_checkable
class GradModulator(Protocol):
    """g_mod: (gradient, state, carry) → (update, new_carry); one window per call, the update is added."""

    # x ↦ c₀
    def init_carry(self, x: Float[Array, "C *spatial"]) -> Any: ...

    # (∇𝒥, x, c) ↦ (Δx, c′), with x ← x + Δx
    def __call__(
        self, grad: Float[Array, "C *spatial"], x: Float[Array, "C *spatial"], carry: Any
    ) -> tuple[Float[Array, "C *spatial"], Any]: ...


# today (vardax)
@runtime_checkable
class CostFunction(Protocol):
    """𝒥: (state, batch, …) → scalar."""

    # x ↦ 𝒥(x)
    def __call__(
        self, x: Float[Array, " N"], batch: Batch, **kwargs: Any
    ) -> Float[Array, ""]: ...


# today (vardax)
@runtime_checkable
class PosteriorAdapter(Protocol):
    """Maps inference output → mean + covariance + provenance."""

    # x⋆ ↦ (x⋆, Σ_x|y, provenance)
    def __call__(
        self, analysis: Float[Array, " N"], model: AnalysisStep, batch: Batch
    ) -> Posterior: ...


# today (vardax)
@runtime_checkable
class Minimiser(Protocol):
    """Wrapper around optimistix.AbstractMinimiser exposing vardax's
    cost-function interface. Carries its own minimiser_adjoint."""

    # x⋆ = argmin 𝒥(x), started from x₀
    def __call__(
        self, cost_fn: CostFunction, x0: Float[Array, " N"], batch: Batch
    ) -> Float[Array, " N"]: ...
```

### Configuration types

```{code-block} python
:caption: Declares the configs of `FourDVarNet` ([](#eq-4dvarnet-update)), `IncrementalFourDVar` ([](#eq-incremental-cost) with the transform [](#eq-cvt)) and `AmortizedPosterior` ([](#eq-amortized-objective)).
:label: code-design-architecture-configs
from typing import Literal

import equinox as eqx


# proposed (architecture.md); FourDVarNet1D/2D take these as constructor kwargs
class SolverConfig(eqx.Module):
    """Config for FourDVarNet inner loop."""

    n_steps: int = eqx.field(static=True)
    # α, the output scale of the default rule, Δx = −α W_out ∗ h′
    alpha: float = 0.2
    prior_weight: float = 1.0
    # No grad_mode enum; adjoints come from the minimiser_adjoint slot.


# today* (vardax); ships n_inner=30, cg_atol=cg_rtol=1e-6, plus covariance_tol
class IncrementalConfig(eqx.Module):
    """Config for IncrementalFourDVar."""

    n_outer: int = eqx.field(static=True, default=3)
    n_inner: int = eqx.field(static=True, default=20)
    cg_atol: float = 1e-5
    cg_rtol: float = 1e-5
    # x₀ − μ_x = L_x z when True
    cvt: bool = eqx.field(static=True, default=True)


# today* (vardax); ships head_type: str = "regression" and no temperature
class AmortizedConfig(eqx.Module):
    head_type: Literal["flow", "score", "regression"] = eqx.field(
        static=True, default="flow"
    )
    n_samples: int = eqx.field(static=True, default=64)
    temperature: float = 1.0
```

### Layer 2 model classes — sketch

```{code-block} python
:caption: Sketches the seven Layer 2 peer classes, from the closed-form BLUE [](#eq-blue-mean) through the 3DVar [](#eq-3dvar-cost), strong [](#eq-strong4dvar-cost), weak [](#eq-weak4dvar-cost) and incremental [](#eq-incremental-cost) 4DVar costs to `FourDVarNet` [](#eq-4dvarnet-cost) and the amortized posterior [](#eq-amortized-objective).
:label: code-design-architecture-models
import diffrax as dfx
import equinox as eqx
import lineax as lx
import optimistix as optx
from jaxtyping import Array, Float, PRNGKeyArray

# Shapes: N = state size; S = posterior samples
# today (pipekit_cycle): ForwardModel, ObservationOperator, AnalysisStep
# today (vardax): Prior, GradModulator, IncrementalConfig, AmortizedConfig
# proposed (architecture.md): SolverConfig
# proposed (D8): Batch, the union of the vardax batch types
# vardax ships every forward_adjoint default as None (keep the forward's own)


# vardax/models/optimal_interpolation.py


# today* (vardax); ships extra CG fields cg_atol, cg_rtol, cg_max_steps, solver
class OptimalInterpolation(eqx.Module):
    """BLUE: x⋆ = μ_x + Σ_x Hᵀ (H Σ_x Hᵀ + Σ_ε)⁻¹ (y − H μ_x). Closed-form."""

    # must have a linear `linearize(μ_x) -> H`
    obs_op: ObservationOperator
    prior_mean: Float[Array, " N"]
    prior_cov_op: lx.AbstractLinearOperator
    obs_cov_op: lx.AbstractLinearOperator

    # x⋆ = μ_x + G (y − H μ_x)
    def __call__(self, batch: Batch) -> Float[Array, " N"]: ...
    def as_analysis_step(self) -> AnalysisStep: ...


# vardax/models/threedvar.py


# today* (vardax)
class ThreeDVar(eqx.Module):
    """3D variational: minimise ‖x-μ_x‖²_B + ‖y-h(x)‖²_R over x."""

    obs_op: ObservationOperator
    prior_mean: Float[Array, " N"]
    prior_cov_op: lx.AbstractLinearOperator
    obs_cov_op: lx.AbstractLinearOperator
    minimiser: optx.AbstractMinimiser
    # today (optimistix)
    minimiser_adjoint: optx.AbstractAdjoint = optx.ImplicitAdjoint()

    # x⋆ = argmin 𝒥(x)
    def __call__(self, batch: Batch) -> Float[Array, " N"]: ...
    def as_analysis_step(self) -> AnalysisStep: ...


# vardax/models/strong_fourdvar.py


# today* (vardax)
class StrongFourDVar(eqx.Module):
    """4DVar, strong constraint. Control = x_0."""

    forward: ForwardModel
    obs_op: ObservationOperator
    prior_mean: Float[Array, " N"]
    prior_cov_op: lx.AbstractLinearOperator
    obs_cov_op: lx.AbstractLinearOperator
    minimiser: optx.AbstractMinimiser
    # today (optimistix)
    minimiser_adjoint: optx.AbstractAdjoint = optx.ImplicitAdjoint()
    # today (diffrax)
    forward_adjoint: dfx.AbstractAdjoint = dfx.RecursiveCheckpointAdjoint()

    # x₀⋆ = argmin 𝒥(x₀)
    def __call__(self, batch: Batch) -> Float[Array, " N"]: ...
    def as_analysis_step(self) -> AnalysisStep: ...


# vardax/models/weak_fourdvar.py


# today* (vardax)
class WeakFourDVar(eqx.Module):
    """4DVar, weak constraint. Control = (x_0, η_1, …, η_T)."""

    forward: ForwardModel
    obs_op: ObservationOperator
    prior_mean: Float[Array, " N"]
    prior_cov_op: lx.AbstractLinearOperator
    obs_cov_op: lx.AbstractLinearOperator
    # Σ_η
    model_err_cov_op: lx.AbstractLinearOperator
    minimiser: optx.AbstractMinimiser
    # today (optimistix)
    minimiser_adjoint: optx.AbstractAdjoint = optx.ImplicitAdjoint()
    # today (diffrax)
    forward_adjoint: dfx.AbstractAdjoint = dfx.RecursiveCheckpointAdjoint()

    # (x₀⋆, η⋆) = argmin 𝒥(x₀, η)
    def __call__(self, batch: Batch) -> Float[Array, " N"]: ...
    def as_analysis_step(self) -> AnalysisStep: ...


# vardax/models/incremental_fourdvar.py


# today* (vardax)
class IncrementalFourDVar(eqx.Module):
    """Operational 4DVar: GN outer + CG inner + CVT.

    Functionally equivalent to StrongFourDVar but with a specialised
    inner solver. Use this for production work."""

    forward: ForwardModel
    obs_op: ObservationOperator
    prior_mean: Float[Array, " N"]
    prior_cov_op: lx.AbstractLinearOperator
    obs_cov_op: lx.AbstractLinearOperator
    config: IncrementalConfig
    # today (diffrax)
    forward_adjoint: dfx.AbstractAdjoint = dfx.RecursiveCheckpointAdjoint()

    # 𝐇_GN δx⋆ = −∇𝒥, repeated n_outer times
    def __call__(self, batch: Batch) -> Float[Array, " N"]: ...
    def as_analysis_step(self) -> AnalysisStep: ...


# vardax/models/fourdvarnet.py


# proposed (architecture.md); ships as FourDVarNet1D / FourDVarNet2D, built from
# sizes with solver_adjoint and no prior / grad_mod / config / forward_adjoint slots
class FourDVarNet(eqx.Module):
    """Learned 4DVar: learned prior g_ae + learned grad modulator g_mod."""

    prior: Prior
    obs_op: ObservationOperator
    grad_mod: GradModulator
    config: SolverConfig
    # Adjoint through the unrolled solver:
    # today (optimistix)
    solver_adjoint: optx.AbstractAdjoint = optx.RecursiveCheckpointAdjoint()
    # Adjoint through any dynamical prior:
    # today (diffrax)
    forward_adjoint: dfx.AbstractAdjoint = dfx.RecursiveCheckpointAdjoint()

    # x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾, with (Δx⁽ⁱ⁾, c⁽ⁱ⁺¹⁾) = g_mod(∇𝒥, x⁽ⁱ⁾, c⁽ⁱ⁾), unrolled
    def __call__(self, batch: Batch) -> Float[Array, " N"]: ...
    def as_analysis_step(self) -> AnalysisStep: ...


# vardax/models/amortized.py


# today (vardax)
class AmortizedPosterior(eqx.Module):
    """Direct q(x | y; ν) head: flow / score / regression."""

    encoder: eqx.Module
    head: eqx.Module
    config: AmortizedConfig

    # E[x | y] under q
    def __call__(self, batch: Batch) -> Float[Array, " N"]: ...
    # x⁽ˢ⁾ ~ q(x | y; ν)
    def sample(
        self, batch: Batch, key: PRNGKeyArray, n: int
    ) -> Float[Array, "S N"]: ...
    # log q(x | y; ν)
    def log_prob(self, x: Float[Array, " N"], batch: Batch) -> Float[Array, ""]: ...
    def as_analysis_step(self) -> AnalysisStep: ...
```

### Data containers

```{code-block} python
:caption: Declares the batch containers that carry y and its mask into the observation term [](#eq-obs-cost), and the `Posterior` that carries x⋆ and Σ_x|y of [](#eq-oi-posterior).
:label: code-design-architecture-containers
import equinox as eqx
import lineax as lx
from jaxtyping import Array, Float, Int

# Shapes: B = windows in the batch; T = times; N = 1D state size;
#   H, W = 2D grid height and width; S = posterior samples


# today* (vardax); ships input, mask, target as "B *sample"
class Batch1D(eqx.Module):
    # y
    input: Float[Array, "B T N"]
    # m
    mask: Float[Array, "B T N"]
    target: Float[Array, "B T N"] | None = None
    # proposed (D9)
    instrument: Int[Array, "B T N"] | None = None
    # proposed (D9)
    obs_err: Float[Array, "B T N"] | None = None


# today* (vardax); ships input, mask, target
class Batch2D(eqx.Module):
    input: Float[Array, "B T H W"]
    mask: Float[Array, "B T H W"]
    target: Float[Array, "B T H W"] | None = None
    # proposed (D9)
    instrument: Int[Array, "B T H W"] | None = None
    # proposed (D9)
    obs_err: Float[Array, "B T H W"] | None = None


# Same shape conventions as v0.3. Multivariate variant supplied via
# Batch2DMultivar (today); 3D via Batch3D (proposed).


# today* (vardax); ships cov, samples, provenance with defaults
class Posterior(eqx.Module):
    # x⋆
    mean: Float[Array, " N"]
    # Σ_x|y
    cov: lx.AbstractLinearOperator | None
    samples: Float[Array, "S N"] | None
    provenance: dict
```

## Package Structure (target)

```
vardax/
├── __init__.py                        # Public API re-exports
├── _src/
│   ├── _types.py                      # Batch*, Posterior, configs
│   ├── protocols.py                   # Prior, GradModulator, CostFunction,
│   │                                  # PosteriorAdapter, Minimiser
│   │                                  # + re-exports of pipekit_cycle protocols
│   ├── costs/
│   │   ├── obs.py                     # obs_cost (with Σ_ε^{-1})
│   │   ├── prior.py                   # prior_cost (with Σ_x^{-1})
│   │   ├── weak.py                    # variational_cost (3D / strong-4D)
│   │   ├── strong.py                  # strong-constraint cost
│   │   ├── weak_constraint.py         # weak-constraint cost (with η)
│   │   ├── incremental.py             # linearised incremental cost
│   │   ├── threedvar.py               # 3DVar cost
│   │   └── blue.py                    # closed-form BLUE
│   ├── obs_operators/
│   │   ├── masked.py                  # MaskedIdentity
│   │   ├── linear.py                  # LinearObs
│   │   ├── averaging_kernel.py        # AveragingKernel
│   │   └── multi_instrument.py        # MultiInstrumentFusion, InstrumentRegistry
│   ├── priors/
│   │   ├── autoencoders.py            # BilinAE, ConvAE, MLP, BilinAE2D*
│   │   ├── identity.py                # IdentityPrior
│   │   ├── dynamical.py               # DynamicalPrior — wraps any ForwardModel
│   │   └── diffusion.py               # score-based prior (planned)
│   ├── grad_mod/
│   │   ├── rules.py                   # GradientDescent (= classical 4DVar baseline), OptaxRule, RecurrentRule
│   │   ├── mlp.py                     # MLPGradMod (planned update rule)
│   │   └── attention.py               # AttentionGradMod (planned update rule)
│   ├── minimisers/
│   │   └── adapters.py                # optimistix.AbstractMinimiser wrappers
│   ├── adjoints/
│   │   └── one_step.py                # Bolte 2023 as optimistix.AbstractAdjoint
│   ├── cvt.py                         # Control-variable transform (gaussx)
│   ├── posterior/
│   │   ├── laplace.py
│   │   ├── gauss_newton.py
│   │   ├── ensemble.py
│   │   └── adapter.py                 # GaussianMarkLikelihood
│   ├── models/
│   │   ├── optimal_interpolation.py   # OptimalInterpolation
│   │   ├── threedvar.py               # ThreeDVar
│   │   ├── strong_fourdvar.py         # StrongFourDVar
│   │   ├── weak_fourdvar.py           # WeakFourDVar
│   │   ├── incremental_fourdvar.py    # IncrementalFourDVar
│   │   ├── fourdvarnet.py             # FourDVarNet
│   │   └── amortized.py               # AmortizedPosterior
│   ├── cycle.py                       # .as_analysis_step() adapters
│   ├── training.py                    # train_step, eval_step, reconstruction_loss
│   └── utils/                         # Demo utilities
│       ├── dynamical_systems.py       # L63 / L96 simulators
│       ├── masks.py
│       ├── noise.py
│       ├── standardize.py
│       ├── preprocessing.py
│       ├── validation.py              # Six-step cycle gates (D12)
│       └── viz.py
├── docs/                              # Math reference + design docs (this directory)
├── notebooks/                         # Jupytext tutorials
└── tests/
    └── test_pipekit_protocols.py      # Conformance suite (Epic 1)
```

## Dependency Stack

**Required:**

```
jax              >= 0.5
jaxlib           >= 0.5
equinox          >= 0.11
optax            >= 0.2
optimistix       >= 0.1
diffrax          >= 0.5
lineax           >= 0.1
gaussx           >= 0.1
jaxtyping        >= 0.2.28
beartype         >= 0.18
einops           >= 0.8
pipekit          >= 0.1
pipekit-cycle    >= 0.1
```

**Optional extras:**

```
pipekit-jax         # [persist]  — JaxModelOp
pipekit-experiment  # [persist]  — ModelRegistry
pipekit-train       # [train]    — Loss / Callback / MetricWriter
filterax            # [ensemble] — EnKF / EnKS / EnKI
coordax             # [coords]   — coordinate-aware Batch construction
numpyro             # [mcmc]     — full Bayesian fallback
xarray              # [data]     — utility scripts
matplotlib          # [viz]      — utility plots
```

**Removed:** `flax` (replaced by equinox), `jaxopt` (replaced by
optimistix).

Build system: `hatchling` (PEP 621). Python ≥ 3.12, < 3.14. MIT license.

## pipekit-cycle Protocol Map (Decision D8)

| Protocol | Satisfied by |
|---|---|
| `pipekit_cycle.ForwardModel` | `DynamicalPrior` wrapper around any `somax` / `plumax` forward; somax / plumax forwards directly |
| `pipekit_cycle.ObservationOperator` | `MaskedIdentity`, `LinearObs`, `AveragingKernel` directly; `MultiInstrumentFusion` via `.to_observation_operator()` adapter |
| `pipekit_cycle.AnalysisStep` | All seven Layer 2 model classes via `.as_analysis_step()` |

See [`pipekit_composition.md`](pipekit_composition.md) for satisfaction
patterns and orchestration recipes.

## CI / Quality Gates

| Check | Command | Scope |
|---|---|---|
| Tests | `uv run pytest tests -x` | Full suite |
| Lint | `uv run ruff check .` | Entire repo |
| Format | `uv run ruff format --check .` | Entire repo |
| Typecheck | `uv run ty check vardax` | Package only |
| Protocol conformance (planned, Epic 1) | `uv run pytest tests/test_pipekit_protocols.py` | All Layer 2 models, all obs operators |

Conventional commits required. The protocol conformance suite is
delivered as part of Epic 1; it is not yet wired into CI on the v0.1.x
codebase.
