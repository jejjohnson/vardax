---
status: accepted
---

# Learned descent: one update rule for every inner solver

This page proposes one abstraction for the inner solver of `FourDVarNet`, the "learning to learn" part of the method. It replaces the ConvLSTM-specific modulator, carry and solver of today with a single update rule that gradient descent, the optax optimisers and the learned ConvLSTM all satisfy. It grows the scope of [vardax#322](https://github.com/jejjohnson/vardax/issues/322), which only asked to rebuild the ConvLSTM on `geonnax.layers.ConvLSTMCell`.

## Motivation

The inner solver of 4DVarNet is a learned optimiser. Each iteration reads the gradient of the variational cost, keeps a memory, and proposes a step (Fablet et al., 2021), as in learning to learn by gradient descent (Andrychowicz et al., 2016) and learned gradient schemes for inverse problems (Adler and Öktem, 2017). Gradient descent, momentum, Adam and the ConvLSTM are all the same shape: a rule fed the gradient that carries a state and returns an update.

The code on `main` does not say so. The `GradModulator` protocol allows any carry, but nothing else does:

- The solver builds the carry itself with `LSTMState1D.zeros(batch, hidden_dim, n)`, so it needs `hidden_dim` and only a ConvLSTM fits (`init_solver_state_1d`, `solve_4dvarnet_1d`, `FourDVarNet1D._call_unrolled`).
- `SolverState1D` and `SolverState2D` name their carry field `lstm`.
- Each rank has its own copy: `ConvLSTMGradMod1D` and `2D` write the gate algebra twice, and there are two carries, two solver states, two `solver_step_*`, two `solve_4dvarnet_*` and two `one_step_solve_4dvarnet_*`.
- The cost 𝒥 = 𝒥_o + β_p 𝒥_p is written out three times, in `solver_step_1d`, `solver_step_2d` and `FourDVarNet1D._call_unrolled`.
- There is no classical baseline in the same loop. `IdentityGradMod` is planned in `api/components.md` but not built, so "does the learned rule beat Adam with the same number of iterations?" cannot be asked.

## User stories

- As a researcher, I want to run 4DVarNet with gradient descent, Adam or the ConvLSTM in the same unrolled solver, so that I can measure what the learned rule adds.
- As a developer, I want to add a GRU, a learned preconditioner or an attention rule by writing one module, without touching the solver or the carry types.
- As a user with a 3-D or multivariate state, I want the solver to work at any rank without a `*3d` copy of every function.

## Background maths

Symbols: x ∈ ℝ^(C×*spatial) is the state of one window (C channels such as time steps or variables), 𝒥 the variational cost, g = ∇ₓ𝒥(x) its gradient, c the carry of the rule, θ its learned parameters and i the iteration.

One iteration of learned descent is

```math
(\Delta x^{(i)}, c^{(i+1)}) = g_\theta(\nabla_x \mathcal{J}(x^{(i)}), x^{(i)}, c^{(i)})
```

```math
x^{(i+1)} = x^{(i)} + \Delta x^{(i)}, \text{ with } c^{(0)} = \mathrm{init\_carry}(x^{(0)}).
```

The update is added, as in optax, so the step size lives inside the rule. Today's form x − αΔx is the case g_θ = −α · (today's modulator).

Every inner solver we use is one rule:

| Rule | Update Δx | Carry c | Learned θ |
|---|---|---|---|
| Gradient descent | −α g | none | none, or α |
| Momentum | v′ = βv + g, Δx = −α v′ | v | none |
| Adam and any optax optimiser | optax's update | optax's state | none |
| Learned preconditioner | −α g − P_θ ∗ g | none | the convolution P_θ |
| ConvLSTM (4DVarNet) | −α g − W_out h′, (h′, s′) = LSTM_θ([g; x], h, s) | (h, s) | the cell and W_out |
| ConvGRU | −α g − W_out h′, h′ = GRU_θ([g; x], h) | h | the cell and W_out |

A learned rule has three parts: the inputs it reads (the gradient, the state, both), a core that updates the carry (a recurrent cell, or nothing), and a readout back to the state channels. The −α g term makes it a residual rule: a learned correction on top of gradient descent. With α = 0 it is today's 4DVarNet modulator.

## Background numerics

- **Residual start.** With α > 0 and the readout initialised at zero, a learned rule starts as gradient descent and training moves it away. Today's rule starts from a random convolution, so the first iterations take random steps.
- **Gradient scale.** The cost is a sum of squares over every entry, so ‖g‖ grows with the window size and the number of observations. An optional input g / rms(g) gives the network a scale-free gradient. It is off by default, so today's behaviour is unchanged.
- **The carry comes from the rule.** `init_carry(x)` returns the carry for a state like x (zeros of the right shape, or optax's `init`), so the solver never needs `hidden_dim`. It is not called `init` because `init` is the constructor of every geonnax and vardax module (`RecurrentRule.init(...)`).
- **Adjoints are unchanged.** The unrolled path (`optimistix.RecursiveCheckpointAdjoint`), `KStepAdjoint` and the implicit fixed-point path keep their meaning; they now act on one generic loop instead of one per rank.

## What it builds on

| Need | Upstream name | State on `main` |
|---|---|---|
| A ConvLSTM and a ConvGRU cell on fields of rank 1 to 3 | `geonnax.layers.ConvLSTMCell`, `ConvLSTMState`, `ConvGRUCell` | open in [geonnax#206](https://github.com/jejjohnson/geonnax/pull/206); needs a geonnax release |
| The classical optimisers as rules | `optax.GradientTransformation` (`init`, `update`) | available (optax is already a vardax dependency) |
| Gradients through the loop | `optimistix` adjoints, vardax's `KStepAdjoint` | available |

Nothing here belongs upstream: the rule and the loop are what vardax owns (`boundaries.md`, "GradModulator protocol + impls").

## API proposal

The protocol gains `init_carry`. One example per call (channels first), and the caller batches with `jax.vmap`, as geonnax layers do.

```python
# Shapes: C state channels (time or variables); *spatial the grid (1 to 3 axes)

# proposed (this page): vardax.GradModulator
class GradModulator(Protocol):
    def init_carry(self, x: Float[Array, "C *spatial"]) -> Carry: ...
    def __call__(
        self, grad: Float[Array, "C *spatial"], x: Float[Array, "C *spatial"], carry: Carry
    ) -> tuple[Float[Array, "C *spatial"], Carry]: ...   # (Δx, c′), Δx is added


# proposed (this page): the rules
class GradientDescent(eqx.Module):
    step_size: float | Array                  # α; an array leaf if it is learned

class OptaxRule(eqx.Module):
    transform: optax.GradientTransformation = eqx.field(static=True)

class RecurrentRule(eqx.Module):
    cell: geonnax.layers.ConvLSTMCell | geonnax.layers.ConvGRUCell
    readout: eqx.nn.Conv                      # W_out: hidden → C, zero at init
    step_size: float = eqx.field(static=True) # α of the residual term; 0 is today's rule
    inputs: tuple[str, ...] = eqx.field(static=True)   # ("grad", "state"), or with "grad_rms"

    @classmethod
    def init(cls, state_channels: int, hidden_channels: int, num_spatial_dims: int,
             *, key, cell: str = "lstm", kernel_size: int = 3,
             step_size: float = 0.0, inputs=("grad", "state")) -> RecurrentRule: ...


# proposed (this page): the loop, any rank, any cost
class DescentState(eqx.Module):
    x: Float[Array, "C *spatial"]
    carry: Carry
    step: int

def learned_descent(
    cost: Callable[[Float[Array, "C *spatial"]], Float[Array, ""]],
    rule: GradModulator,
    x0: Float[Array, "C *spatial"],
    n_steps: int,
    *,
    adjoint: optx.AbstractAdjoint = optx.RecursiveCheckpointAdjoint(),
) -> Float[Array, "C *spatial"]: ...
```

`FourDVarNet1D` and `FourDVarNet2D` keep their names and priors and take the rule as a slot, `grad_mod: GradModulator`, defaulting to `RecurrentRule.init(..., cell="lstm", step_size=0.0)`, which is today's model. Their call builds the cost once, `cost = lambda x: obs_cost(x) + β_p prior_cost(x)`, and runs `jax.vmap` of `learned_descent` over the batch.

What goes, in one step (vardax has no outside users of these names: sesmax, plumax and somax import none of them):

| Today | After |
|---|---|
| `ConvLSTMGradMod1D`, `ConvLSTMGradMod2D` | `RecurrentRule.init(..., cell="lstm")` |
| `LSTMState1D`, `LSTMState2D` | `geonnax.layers.ConvLSTMState`, from `rule.init_carry(x)` |
| `SolverState1D`, `SolverState2D` | `DescentState` |
| `solver_step_1d/2d`, `solve_4dvarnet_1d/2d`, `init_solver_state_1d/2d` | `learned_descent` (and its step, `descent_step`) |
| `one_step_solve_4dvarnet_1d/2d` | `learned_descent(..., adjoint=KStepAdjoint(k))` |
| the planned `IdentityGradMod` | `GradientDescent` |

## Examples

```python
import jax, optax, vardax as vdx

# the classical baseline and Adam, in the same loop as the learned rule
gd = vdx.GradientDescent(step_size=0.2)
adam = vdx.OptaxRule(optax.adam(1e-2))
lstm = vdx.RecurrentRule.init(state_channels=5, hidden_channels=32,
                              num_spatial_dims=2, key=key, step_size=0.2)

# one window; obs_cost_2d and prior_cost are today's cost terms
cost = lambda x: vdx.obs_cost_2d(x, y, mask) + beta * vdx.prior_cost(x, prior(x))
for rule in (gd, adam, lstm):
    x_star = vdx.learned_descent(cost, rule, x0, n_steps=15)

# a GRU on a 3-D state: no new class, no new carry type
gru = vdx.RecurrentRule.init(state_channels=4, hidden_channels=16,
                             num_spatial_dims=3, key=key, cell="gru")

# 4DVarNet with the rule as a slot, batched by vmap inside the model
model = vdx.FourDVarNet2D(state_dim=..., n_time=5, grad_mod=lstm, key=key)
```

These examples are proposals; the names they call do not exist yet.

## Plan

1. `GradModulator.init_carry`, the three rules, `DescentState`, `descent_step` and `learned_descent`, with tests: `GradientDescent` equals hand-written descent; `OptaxRule(optax.sgd(α))` equals `GradientDescent(α)`; `RecurrentRule` with α = 0 and the LSTM matches today's `ConvLSTMGradMod2D` given the same weights (the two input biases summed into one); `jit`, `vmap` and `grad` through the loop.
2. `FourDVarNet1D/2D` on the loop, with the `grad_mod` slot and one cost; remove the rank copies listed above.
3. Chapter 9 (`09_4dvarnet.md`) and `api/components.md` rewritten around the update rule and the table above.

Step 1 waits for a geonnax release with [geonnax#206](https://github.com/jejjohnson/geonnax/pull/206).

## Decisions

Settled by the maintainer on 1 Dec 2026:

1. **One example per call.** The rules and the loop take one window, channels first, and the caller batches with `jax.vmap`, as geonnax layers do.
2. **Residual default.** `step_size=0.0`, so the default rule is today's model; a positive step size starts a model as gradient descent.
3. **Scale-free gradient.** `"grad_rms"` is an opt-in input, off by default.

## References

- Andrychowicz, M. et al. (2016), "Learning to learn by gradient descent by gradient descent", NeurIPS.
- Adler, J. and Öktem, O. (2017), "Solving ill-posed inverse problems using iterative deep neural networks", Inverse Problems 33(12), 124007.
- Fablet, R., Chapron, B., Drumetz, L., Mémin, E., Pannekoucke, O. and Rousseau, F. (2021), "Learning variational data assimilation models and solvers", Journal of Advances in Modeling Earth Systems 13(10).
