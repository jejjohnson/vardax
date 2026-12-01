# Training & Adjoints

Training a learned solver means differentiating *through* an inner
optimisation loop, and how you do that determines memory cost and gradient
quality. The adjoint strategies here make that choice explicit and
swappable — see [Adjoint Methods](https://jejjohnson.github.io/vardax/adjoint-methods/) in the
Mathematical Reference for the trade-offs. Around them sit the loss
functions and train/eval steps for [4DVarNet](models.md) and the
[amortized posteriors](amortized.md), and the update rules of learned descent
that 4DVarNet trains in place of a hand-tuned inner optimiser.

## Adjoint strategies

Implementations of `vardax.adjoints` (Decision D15): full
backpropagation with checkpointed memory (`RecursiveCheckpointAdjoint`),
truncated one-step gradients (`OneStepAdjoint`, accepted by
[`learned_descent`](costs_priors.md)), and
implicit differentiation at a fixed point (`ImplicitAdjoint`, pairing with
`solve_4dvarnet_1d_fixedpoint`). All three are also accessible via the
`vardax.adjoints` submodule namespace. Use
[`assert_adjoint_calibrated`](utils.md) to verify a cheap adjoint against
the exact one before trusting it.

`RecursiveCheckpointAdjoint` and `ImplicitAdjoint` are re-exported from
[optimistix](https://docs.kidger.site/optimistix/) for one-stop import;
see the optimistix documentation for their full signatures:

- `vardax.RecursiveCheckpointAdjoint` —
  [`optimistix.RecursiveCheckpointAdjoint`](https://docs.kidger.site/optimistix/api/adjoints/),
  exact reverse-mode backpropagation through the unrolled inner loop with
  binomial checkpointing (the default).
- `vardax.ImplicitAdjoint` —
  [`optimistix.ImplicitAdjoint`](https://docs.kidger.site/optimistix/api/adjoints/),
  implicit-function-theorem differentiation at a fixed point; pair with
  `solve_4dvarnet_1d_fixedpoint`.

`KStepAdjoint(k)` is vardax's own truncated adjoint — warmup under
`stop_gradient`, then `k` differentiable steps; `OneStepAdjoint` is the
`k=1` alias (Bolte, Pauwels &
Vaiter, NeurIPS 2023):

::: vardax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [KStepAdjoint, OneStepAdjoint, to_optimistix_adjoint]

## Update rules

The inner solver of 4DVarNet is learned descent, $(\Delta\vect{x}, \vect{c}') = g_\theta(\nabla_{\vect{x}} \mathcal{J}, \vect{x}, \vect{c})$ followed by $\vect{x} \leftarrow \vect{x} + \Delta\vect{x}$, and every rule satisfies the [`GradModulator`](protocols.md) Protocol: `GradientDescent` is the classical step, `OptaxRule` runs any optax optimiser as a baseline in the same loop, and `RecurrentRule` is the learned rule on a geonnax ConvLSTM or ConvGRU cell, for fields with 1 to 3 spatial axes. Each rule builds its own carry with `init_carry`.

::: vardax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [GradientDescent, OptaxRule, RecurrentRule]

## Losses & steps

Outer-loop training: reconstruction-based losses for 4DVarNet, the
negative-log-likelihood loss for amortized posteriors, and the
optax-driven `train_step` / `amortized_train_step` / `eval_step` that
consume them.

::: vardax
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [reconstruction_loss, train_loss_fn, train_step, eval_step, amortized_nll_loss_fn, amortized_train_step]
