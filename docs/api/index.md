# API Reference

vardax is JAX-native variational data assimilation: seven peer analysis
methods — from [Optimal Interpolation](https://jejjohnson.github.io/vardax/oi-blue/) through
[learned 4DVarNet](https://jejjohnson.github.io/vardax/dvarnet/) — plus the observation operators,
priors, posterior adapters, and training loops that surround them. The
reference is organised by area rather than dumped as one flat page:

| Section | What's inside |
|---------|---------------|
| [Models](models.md) | The seven peer analysis methods — `OptimalInterpolation`, `ThreeDVar`, `StrongFourDVar`, `WeakFourDVar`, `IncrementalFourDVar`, `FourDVarNet1D`, `FourDVarNet2D` |
| [Amortized Inference](amortized.md) | `AmortizedPosterior` and its observation encoders and posterior heads (regression, conditional flow, score diffusion) |
| [Observation Operators](obs_operators.md) | `LinearObs`, `CallableObs`, `MaskedIdentity`, `AveragingKernel`, multi-instrument fusion, and the instrument registry |
| [Posterior Covariance](posterior.md) | The `Posterior` container and the Laplace / Gauss-Newton / ensemble adapters that build it |
| [Costs, Priors & Solvers](costs_priors.md) | Variational cost functions, learned and analytic priors, and the 4DVarNet inner-loop solver functions |
| [Training & Adjoints](training.md) | Loss functions and train/eval steps, adjoint strategies, and ConvLSTM gradient modulators |
| [Cycle Integration](cycle.md) | `VarDACycle` / `VarSmootherCycle` factories over pipekit-cycle |
| [Protocols & Types](protocols.md) | The structural Protocols every component satisfies, plus the batch and LSTM-state type aliases |
| [Utilities & Diagnostics](utils.md) | Lorenz-96 simulation, six-step validation gates (SBC and friends), and plotting helpers |

## Import conventions

Everything documented here is importable from the top-level namespace:

```python
import jax
import jax.numpy as jnp
import lineax as lx
import pipekit_cycle as pc
import vardax as vdx

# Shapes: T = 0 steps, so T + 1 = 1 time; D_x = 4 grid cells

state_structure = jax.ShapeDtypeStruct((1, 4), jnp.float32)
# μ_x = 0
background = jnp.zeros((1, 4))  # (T + 1, D_x)
# today (lineax)
# Σ_x = Σ_ε = I
identity = lx.IdentityLinearOperator(state_structure)  # (D_x, D_x) op
# today (vardax)
# 𝒥(x) = ½ ‖x − μ_x‖²_Σ_x⁻¹ + ½ ‖y − h(x)‖²_Σ_ε⁻¹
model = vdx.ThreeDVar(
    obs_op=vdx.MaskedIdentity(),
    prior_mean=background,
    prior_cov_op=identity,
    obs_cov_op=identity,
)
# today (vardax)
step = model.as_analysis_step()
# today (pipekit_cycle)
print(isinstance(step, pc.AnalysisStep))
```

Three public submodules are also bound into the package namespace for the
access patterns used in the design docs — `vdx.amortized.AmortizedPosterior`,
`vdx.cycle.VarDACycle`, and `vdx.adjoints.OneStepAdjoint` resolve after a
plain `import vardax`. Everything under `vardax._src` is private;
import paths there may change without notice.

## Division of labour

vardax deliberately implements only the variational-DA layer:

- **Linear algebra delegates to [gaussx](https://jejjohnson.github.io/gaussx/).**
  Covariances are lazy lineax operators; inverses, diagonals, and ensemble
  covariances route through `gaussx_linalg.inv`, `gaussx_linalg.diag`, and
  `gaussx_infer.ensemble_covariance` rather than being materialised here.
- **Orchestration delegates to [pipekit-cycle](https://github.com/jejjohnson/pipekit).**
  Every model exposes `.as_analysis_step()`, returning an object that
  satisfies the pipekit `AnalysisStep` Protocol, and the
  [Cycle Integration](cycle.md) factories wire whole assimilation cycles
  together.
