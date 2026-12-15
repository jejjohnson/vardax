---
numbering:
  enumerator: "24.%s"
---

# Learned descent

A satellite altimeter measures sea-surface height along its ground track, and clouds of missing points (rain flags, land, a tracker that lost lock) leave a third of the track observed.
Filling the gaps is a variational problem: the field should match the observations where there are some and be smooth where there are none.
In an operational system or inside a learned model the minimisation gets a budget of a few iterations, not a run to convergence, and what matters is how close those few iterations get to the true field.

This chapter writes every inner solver vardax uses as one update rule, so gradient descent, the optax optimisers and the learned rule of 4DVarNet ([chapter 9](09_4dvarnet.md)) run in the same loop and can be compared on the same budget.
It sets up the along-track problem, writes the rule and its variants, checks the classical rules against the exact minimiser, trains a learned rule, shows how a learned rule fails outside the budget it was trained for, and says when one is worth training.

## The along-track problem

The state is the sea-surface-height anomaly $\vect{x} \in \mathbb{R}^{C \times N}$ on $N = 64$ points of one track, $C = 1$ channel, with a toy spacing of 7 km (448 km of track).
The observations $\vect{y} \in \mathbb{R}^{C \times N}$ are the true field where the mask $\vect{m} \in \{0, 1\}^{C \times N}$ is 1 (about 30 % of the points) and 0 elsewhere.
The cost asks for agreement with the observed points and penalises roughness:

$$\mathcal{J}(\vect{x}) = \Vert \vect{m} \odot (\vect{x} - \vect{y}) \Vert_2^2 + \lambda \Vert \mat{D} \vect{x} \Vert_2^2$$ (eq-ld-cost)

where $\mat{D} \in \mathbb{R}^{(N-1) \times N}$ takes first differences along the track and $\lambda > 0$ weights the smoothness, here $\lambda = 4$.
Its minimiser solves a linear system,

$$(\mat{M} + \lambda \mat{D}^\top \mat{D}) \vect{x}^\star = \mat{M} \vect{y}$$ (eq-ld-exact)

where $\mat{M} = \mathrm{diag}(\vect{m}) \in \mathbb{R}^{N \times N}$, so the exact answer is available to check every rule against.

:::{table} The symbols of the along-track problem.
:label: tbl-ld-symbols

| Symbol | Shape | Unit | Meaning | In code |
|---|---|---|---|---|
| $\vect{x}$ | $C \times N$ | m | sea-surface-height anomaly, the iterate | `x` |
| $\vect{y}$ | $C \times N$ | m | observed anomaly, 0 where unobserved | `track_obs` |
| $\vect{m}$ | $C \times N$ | – | 1 where observed | `track_mask` |
| $\lambda$ | scalar | – | smoothness weight | `smoothing` |
| $\alpha$ | scalar | m² per unit of $\mathcal{J}$ | step size of gradient descent | `step_size` |
| $K$ | integer | – | iteration budget | `budget` |
:::

The tracks are simulated as three mesoscale waves of 100 to 300 km wavelength and 2.5 to 7.5 cm amplitude, so the chapter runs anywhere; the along-track anomalies of an L3 altimetry product drop in for `truth` and its quality flags for `mask`.

```{code-block} python
:caption: Simulates along-track sea-surface-height anomalies with a third of the points observed, builds the cost of each track, and solves for its exact minimiser.
:label: code-ld-problem
import jax
import jax.numpy as jnp
import optax
from pipekit_train import ArrayDataset, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp

import vardax as vdx

# Shapes: N_track tracks; C = 1 channel; N = 64 points; K iterations

n_points = 64
spacing_km = 7.0
smoothing = 4.0
# s, the distance along the track (km)
along_track = spacing_km * jnp.arange(n_points)  # (N,)


# user
def simulate(key, n_tracks):
    """Tracks of three mesoscale waves (m), and masks with 30 % observed."""
    key_amp, key_wave, key_phase, key_mask = jax.random.split(key, 4)
    amplitude = 0.05 * jax.random.uniform(  # (N_track, 3) m
        key_amp, (n_tracks, 3), minval=0.5, maxval=1.5
    )
    wavelength = jax.random.uniform(  # (N_track, 3) km
        key_wave, (n_tracks, 3), minval=100.0, maxval=300.0
    )
    phase = jax.random.uniform(key_phase, (n_tracks, 3), maxval=2 * jnp.pi)
    # η(s) = ∑ₖ aₖ sin(2π s / Lₖ + φₖ)
    angle = (  # (N_track, 3, N)
        2 * jnp.pi * along_track / wavelength[..., jnp.newaxis]
        + phase[..., jnp.newaxis]
    )
    waves = amplitude[..., jnp.newaxis] * jnp.sin(angle)  # (N_track, 3, N)
    truth = jnp.sum(waves, axis=1, keepdims=True)  # (N_track, C, N)
    # m ~ Bernoulli(0.3)
    mask = jax.random.bernoulli(  # (N_track, C, N)
        key_mask, 0.3, truth.shape
    ).astype(truth.dtype)
    return truth, mask


# user
def track_cost(track_obs, track_mask):
    """𝒥 of one track, a function of the iterate."""

    def cost(x):
        # ‖m ⊙ (x − y)‖²
        misfit = jnp.sum((track_mask * (x - track_obs)) ** 2)
        # ‖D x‖², first differences along the track
        roughness = jnp.sum(jnp.diff(x, axis=-1) ** 2)
        # 𝒥 = ‖m ⊙ (x − y)‖² + λ ‖D x‖²
        return misfit + smoothing * roughness

    return cost


# user
def exact_minimiser(track_obs, track_mask):
    """x* from (M + λ DᵀD) x* = M y, a dense solve on one track."""
    differences = jnp.diff(jnp.eye(n_points), axis=0)  # (N − 1, N)
    normal = jnp.diag(track_mask[0]) + smoothing * differences.T @ differences
    return jnp.linalg.solve(normal, track_mask[0] * track_obs[0])[jnp.newaxis]


# user
def rmse_cm(field, truth):
    """Root-mean-square error in centimetres."""
    return 100 * float(jnp.sqrt(jnp.mean((field - truth) ** 2)))


train_truth, train_mask = simulate(jax.random.PRNGKey(0), 128)
train_obs = train_mask * train_truth  # (N_track, C, N), y = m ⊙ x_true
test_truth, test_mask = simulate(jax.random.PRNGKey(1), 64)
test_obs = test_mask * test_truth  # (N_track, C, N)
exact = jax.vmap(exact_minimiser)(test_obs, test_mask)  # (N_track, C, N)
print(f"exact minimiser of 𝒥: {rmse_cm(exact, test_truth):.2f} cm from the truth")
```

```text
exact minimiser of 𝒥: 3.60 cm from the truth
```

Even the exact minimiser misses the truth by a few centimetres: the gaps are filled by smoothness alone, and the cost knows nothing about the waves.

## One update rule for every inner solver

Gradient descent, momentum, Adam and the learned solver of 4DVarNet all read the gradient of the cost, keep a memory and return a step.
Learned descent writes that as one rule,

$$(\Delta\vect{x}^{(i)}, \vect{c}^{(i+1)}) = g_\theta(\nabla_{\vect{x}} \mathcal{J}(\vect{x}^{(i)}), \vect{x}^{(i)}, \vect{c}^{(i)}), \text{ with } \vect{x}^{(i+1)} = \vect{x}^{(i)} + \Delta\vect{x}^{(i)}$$ (eq-ld-rule)

where $g_\theta$ is the rule with parameters $\gvect{\theta}$, $\vect{c}^{(i)}$ its carry (none for gradient descent, a velocity for momentum, a hidden field for a recurrent rule), $\Delta\vect{x}^{(i)} \in \mathbb{R}^{C \times N}$ the update, and $i = 0, \ldots, K - 1$.
The update is added, as in optax, so the step size lives inside the rule, and the rule builds its first carry itself, $\vect{c}^{(0)} = \text{init\_carry}(\vect{x}^{(0)})$.
In vardax a rule is any [`GradModulator`](xref:api#vardax.GradModulator), and [`learned_descent`](xref:api#vardax.learned_descent) runs one on one track; `jax.vmap` runs it over many.

:::{table} The rules of learned descent, with their update, their carry and what is learned.
:label: tbl-ld-rules

| Rule | Update $\Delta\vect{x}$ | Carry $\vect{c}$ | Learned $\gvect{\theta}$ | In vardax |
|---|---|---|---|---|
| Gradient descent | $-\alpha \nabla_{\vect{x}} \mathcal{J}$ | none | none | `GradientDescent(alpha)` |
| Momentum | $\vect{v}' = \beta \vect{v} + \nabla_{\vect{x}} \mathcal{J}$, $\Delta\vect{x} = -\alpha \vect{v}'$ | $\vect{v}$ | none | `OptaxRule(optax.sgd(alpha, momentum=beta))` |
| Adam | optax's moments and step | both moments | none | `OptaxRule(optax.adam(eta))` |
| Recurrent | $-\alpha \nabla_{\vect{x}} \mathcal{J} - s \mat{W}_\text{out} * \vect{h}'$ | $\vect{h}$ (and a cell field) | the cell and $\mat{W}_\text{out}$ | `RecurrentRule.init(..., cell="gru")` |
:::

A step size that keeps gradient descent stable follows from the curvature of [](#eq-ld-cost): its Hessian is $2(\mat{M} + \lambda \mat{D}^\top \mat{D})$, whose largest eigenvalue is at most $2(1 + 4\lambda)$, so $\alpha = 1/(1 + 4\lambda)$ is safe.

```{code-block} python
:caption: Runs three classical rules for a budget of K = 5 iterations on every test track, and once more for 200.
:label: code-ld-classical
# today (vardax)
# α = 1/(1 + 4λ), below 2/λ_max of the Hessian 2(M + λ DᵀD)
step_size = 1.0 / (1.0 + 4.0 * smoothing)
rules = {
    "gradient descent": vdx.GradientDescent(step_size),
    "momentum": vdx.OptaxRule(optax.sgd(step_size, momentum=0.9)),
    "Adam": vdx.OptaxRule(optax.adam(0.01)),
}


# user
def solve_tracks(rule, track_obs, track_mask, budget):
    """K iterations of learned descent from x⁽⁰⁾ = m ⊙ y, on every track."""

    def one_track(obs, mask):
        # today (vardax)
        # x⁽ⁱ⁺¹⁾ = x⁽ⁱ⁾ + Δx⁽ⁱ⁾, i = 0, …, K − 1
        return vdx.learned_descent(track_cost(obs, mask), rule, mask * obs, budget)

    return jax.vmap(one_track)(track_obs, track_mask)  # (N_track, C, N)


for name, rule in rules.items():
    after_5 = rmse_cm(solve_tracks(rule, test_obs, test_mask, 5), test_truth)
    after_200 = rmse_cm(solve_tracks(rule, test_obs, test_mask, 200), test_truth)
    print(f"{name:>16}: {after_5:.2f} cm after 5 iterations, {after_200:.2f} cm after 200")
```

```text
gradient descent: 4.21 cm after 5 iterations, 3.54 cm after 200
        momentum: 4.01 cm after 5 iterations, 3.60 cm after 200
            Adam: 3.78 cm after 5 iterations, 3.60 cm after 200
```

With five iterations none of the classical rules reaches the minimiser's 3.60 cm, and Adam gets closest at 3.78 cm.
After 200 iterations momentum and Adam sit on the minimiser, and gradient descent is still on its way there (3.54 cm against the truth).

## Agreement with the exact minimiser

The classical rules minimise [](#eq-ld-cost), so run long enough they must reach $\vect{x}^\star$ of [](#eq-ld-exact).
The loop itself is checked against a hand-written one: momentum carries a velocity, so the check also shows that the carry is threaded through every iteration.

```{code-block} python
:caption: Checks that momentum and gradient descent converge to the dense solve, and that learned_descent equals a hand-written loop of descent_step.
:label: code-ld-agreement
for name in ("gradient descent", "momentum"):
    converged = solve_tracks(rules[name], test_obs, test_mask, 3000)
    gap_cm = 100 * float(jnp.max(jnp.abs(converged - exact)))
    print(f"{name:>16}: max |x − x*| = {gap_cm:.4f} cm after 3000 iterations")

# x⁽⁰⁾ = m ⊙ y on the first test track
obs, mask = test_obs[0], test_mask[0]  # (C, N)
cost = track_cost(obs, mask)
rule = rules["momentum"]
# today (vardax)
# (x⁽⁰⁾, c⁽⁰⁾, 0), with c⁽⁰⁾ = init_carry(x⁽⁰⁾)
state = vdx.DescentState(x=mask * obs, carry=rule.init_carry(mask * obs), step=0)
for _ in range(5):
    # today (vardax)
    # (Δx, c′) = g_θ(∇ₓ𝒥, x, c), x ← x + Δx
    state = vdx.descent_step(state, cost, rule)
by_loop = vdx.learned_descent(cost, rule, mask * obs, 5)  # (C, N)
print(f"hand loop against learned_descent: {float(jnp.max(jnp.abs(state.x - by_loop))):.1e} m")
```

```text
gradient descent: max |x − x*| = 0.0001 cm after 3000 iterations
        momentum: max |x − x*| = 0.0000 cm after 3000 iterations
hand loop against learned_descent: 5.6e-09 m
```

Both rules land on the dense solution to well under a millimetre, and the hand-written loop and `learned_descent` agree to round-off.

## Training a rule for the budget

A learned rule is trained for a budget: its parameters minimise the error after $K$ iterations against the true field, averaged over training tracks,

$$\mathcal{L}(\gvect{\theta}) = \frac{1}{N_\text{track}} \sum_{j=1}^{N_\text{track}} \Vert \vect{x}_j^{(K)}(\gvect{\theta}) - \vect{x}_{\text{true}, j} \Vert_2^2$$ (eq-ld-loss)

where $\vect{x}_j^{(K)}(\gvect{\theta})$ is the iterate after $K$ steps of [](#eq-ld-rule) on track $j$ and $\vect{x}_{\text{true}, j}$ its true field.
The gradient flows back through all $K$ iterations ([chapter 12](12_adjoint_methods.md) gives the cheaper adjoints).

[`RecurrentRule`](xref:api#vardax.RecurrentRule) is the learned rule: a convolutional GRU or LSTM cell (from geonnax) reads the gradient and the iterate, and a readout convolution $\mat{W}_\text{out}$ maps its hidden field $\vect{h}'$ back to the state,

$$\Delta\vect{x} = -\alpha \nabla_{\vect{x}} \mathcal{J} - s \mat{W}_\text{out} * \vect{h}', \text{ with } \vect{h}' = \text{cell}_\theta([\nabla_{\vect{x}} \mathcal{J}; \vect{x}], \vect{h})$$ (eq-ld-recurrent)

where $s$ is a fixed output scale and $*$ a convolution along the track.
With $\alpha > 0$ the readout starts at zero, so before training the rule is gradient descent and training learns a correction on top of it.

```{code-block} python
:caption: Trains a residual GRU rule for a budget of K = 5 iterations on 128 training tracks, and scores it on the test tracks.
:label: code-ld-train
budget = 5
# today (vardax)
# Δx = −α ∇ₓ𝒥 − s W_out ∗ h′, with W_out = 0 at the start
learned = vdx.RecurrentRule.init(
    1, 8, 1, key=jax.random.PRNGKey(2), cell="gru", step_size=step_size, kernel_size=5
)


# user
class TrackLoss:
    """ℒ(θ) = mean ‖x⁽ᴷ⁾(θ) − x_true‖² over a batch of tracks."""

    def loss_fn(self, rule, batch, key):
        (obs, mask), truth = batch
        loss = jnp.mean((solve_tracks(rule, obs, mask, budget) - truth) ** 2)
        return loss, {"loss": loss}


untrained = rmse_cm(solve_tracks(learned, test_obs, test_mask, budget), test_truth)
# today (pipekit_train)
# θ ← 150 Adam steps on ℒ(θ), every training track at each step
fitted, _ = TrainingLoop(
    EquinoxModelOp(learned),
    ArrayDataset((train_obs, train_mask), train_truth),  # one row per track
    task=TrackLoss(),
    optimizer_config={"name": "adam", "lr": 3e-3},
    max_steps=150,
    batch_size=train_truth.shape[0],
).run()
learned = fitted.module
trained = rmse_cm(solve_tracks(learned, test_obs, test_mask, budget), test_truth)
print(f"recurrent rule before training: {untrained:.2f} cm after {budget} iterations")
print(f"recurrent rule after training:  {trained:.2f} cm after {budget} iterations")
```

```text
recurrent rule before training: 4.21 cm after 5 iterations
recurrent rule after training:  2.35 cm after 5 iterations
```

Before training the rule is gradient descent, to the last digit.
After training it beats every classical rule on the same budget, and it also beats the exact minimiser of the cost: it was trained on the truth, not on $\mathcal{J}$, so it learned what a mesoscale wave looks like where the cost only knew smoothness.

## Numerics

- **The residual start.** With $\alpha > 0$ and a zero readout, the first gradient of [](#eq-ld-loss) is that of gradient descent, and training cannot start from steps worse than the classical ones. With $\alpha = 0$ (the default, which is 4DVarNet's rule) the readout starts random and so do the first steps.
- **The scale of the gradient.** The cost is a sum of squares, so $\Vert \nabla_{\vect{x}} \mathcal{J} \Vert$ grows with the number of points and of observations, and a rule trained on one size of window sees larger inputs on another. `inputs=("grad_rms", "state")` feeds the network $\nabla_{\vect{x}} \mathcal{J} / \mathrm{rms}(\nabla_{\vect{x}} \mathcal{J})$ instead, which does not change with that scale.
- **The carry belongs to the rule.** `init_carry` builds it for the iterate's shape and dtype, so the loop needs no hidden size and runs on any rank.
- **Gradients through the loop.** `learned_descent(..., adjoint=KStep(k))` keeps gradients through the last $k$ iterations only ([chapter 12](12_adjoint_methods.md)); the classical rules need none, since nothing is learned.

## When it breaks

A learned rule is trained for its budget and nothing guarantees what it does after it.
Gradient descent keeps improving with more iterations; the trained rule was never asked to stop moving.

```{code-block} python
:caption: Runs the rule trained for K = 5 iterations for longer budgets, next to gradient descent.
:label: code-ld-horizon
for longer in (5, 20, 100):
    learned_error = rmse_cm(solve_tracks(learned, test_obs, test_mask, longer), test_truth)
    descent_error = rmse_cm(
        solve_tracks(rules["gradient descent"], test_obs, test_mask, longer), test_truth
    )
    print(f"K = {longer:>3}: learned {learned_error:8.2f} cm, gradient descent {descent_error:.2f} cm")
```

```text
K =   5: learned     2.35 cm, gradient descent 4.21 cm
K =  20: learned    36.06 cm, gradient descent 3.69 cm
K = 100: learned   770.49 cm, gradient descent 3.47 cm
```

Past its budget the learned rule walks away from the answer, to 36 cm after 20 iterations and almost 8 m after 100, while gradient descent stays within about a millimetre of the minimiser's 3.60 cm.
Train a rule at the budget it will run with, and evaluate it at that budget; a model that may run longer needs a rule trained across budgets, or the cheaper adjoints of [chapter 12](12_adjoint_methods.md) to make long budgets affordable to train.
A rule also inherits the statistics of its training fields: tracks with other wavelengths, other coverage or another variable are outside what it learned, which is the usual limit of a learned prior ([chapter 9](09_4dvarnet.md)).

## When a learned rule is the right answer

- The budget is fixed and small: an analysis inside a training loop, a real-time product, a model that unrolls its solver.
- Training pairs of observations and true fields exist, from a reanalysis, a nature run or simulated tracks.
- The classical rules are the baseline: run `GradientDescent` and an `OptaxRule` in the same `learned_descent` loop at the same budget before trusting a learned rule's gain.

When the budget is large or the answer must be the minimiser of $\mathcal{J}$ itself, use a classical minimiser ([chapter 5](05_threedvar.md)).

## See also

- [Chapter 9](09_4dvarnet.md): 4DVarNet, which trains the prior and the rule together.
- [Chapter 12](12_adjoint_methods.md): the adjoints that make gradients through long budgets affordable.
- The design page [`design/learned_descent.md`](design/learned_descent.md): why the rules share one protocol.

## References

- Andrychowicz, M., et al. (2016). *Learning to learn by gradient descent by gradient descent.* NeurIPS.
- Adler, J., & Öktem, O. (2017). *Solving ill-posed inverse problems using iterative deep neural networks.* Inverse Problems 33(12), 124007.
- Fablet, R., Chapron, B., Drumetz, L., Mémin, E., Pannekoucke, O., & Rousseau, F. (2021). *Learning variational data assimilation models and solvers.* JAMES 13(10).
- Cho, K., et al. (2014). *Learning phrase representations using RNN encoder–decoder for statistical machine translation.* EMNLP.
