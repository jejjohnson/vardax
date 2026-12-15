"""Integration adapter for ``pipekit-train``: a vardax model trains in a ``TrainingLoop``.

A vardax model takes a whole ``Batch1D`` or ``Batch2D`` and solves its windows
together, so it trains through a task that hands it the batch, not through a
per-sample ``pipekit_train.Loss``. The windows go in as an ``ArrayDataset``:

```python
from pipekit_train import ArrayDataset, History, TrainingLoop
from pipekit_train.backends.equinox import EquinoxModelOp
from vardax.adapters.pipekit_train import ReconTask

history = History()
trained, artifact = TrainingLoop(
    EquinoxModelOp(model),
    ArrayDataset(batch_train, batch_train.target),
    val_dataset=ArrayDataset(batch_val, batch_val.target, split="val"),
    task=ReconTask(),
    optimizer_config={"name": "adam", "lr": 1e-3},
    max_steps=1_000,
    batch_size=8,
    callbacks=(history,),
).run()
model = trained.module
```
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float

from vardax._src.errors import MissingInputError
from vardax._src.training import amortized_nll_loss_fn, train_loss_fn


class ReconTask:
    """The reconstruction loss of a vardax model, as a ``pipekit_train`` task.

        ℒ(θ) = mean((x̂_θ(y, m) − x)²)

    The Equinox backend of ``pipekit_train.TrainingLoop`` calls
    ``loss_fn(model, batch, key)`` with ``batch = (windows, targets)``, the rows
    of an ``ArrayDataset(batch, batch.target)`` stacked along the batch axis;
    the windows are a ``Batch1D`` or ``Batch2D`` with the observations y, the
    mask m and the target x. The model reconstructs x̂_θ from the whole batch
    and the loss is `vardax.train_loss_fn`; validation reports the same
    ``"loss"``.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> from vardax.adapters.pipekit_train import ReconTask
        >>> model = vdx.FourDVarNet1D(
        ...     state_dim=4,
        ...     n_time=3,
        ...     latent_dim=2,
        ...     hidden_dim=3,
        ...     n_solver_steps=1,
        ...     key=jax.random.PRNGKey(0),
        ... )
        >>> ones = jnp.ones((2, 3, 4))
        >>> batch = vdx.Batch1D(input=ones, mask=ones, target=ones)
        >>> loss, metrics = ReconTask().loss_fn(model, (batch, batch.target), None)
        >>> bool(jnp.allclose(loss, vdx.train_loss_fn(model, batch)))
        True
        >>> list(metrics)
        ['loss']
    """

    def loss_fn(
        self,
        model: Any,
        batch: tuple[Any, Any],
        key: Any,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        """ℒ on one batch of windows, and ``{"loss": ℒ}`` for the logs.

        Args:
            model: The vardax model being trained.
            batch: ``(windows, targets)`` from the loop; the targets are read
                from ``windows.target``.
            key: The loop's PRNG key for this step (unused).

        Returns:
            The scalar loss and its metrics dict.

        Raises:
            MissingInputError: If the windows carry no target.
        """
        del key
        windows, _ = batch
        if getattr(windows, "target", None) is None:
            raise MissingInputError(
                "ReconTask needs windows with a target; unlabelled windows "
                "cannot be trained on."
            )
        loss = train_loss_fn(model, windows)
        return loss, {"loss": loss}


class PriorTask:
    """Pre-training of a prior as an autoencoder, as a ``pipekit_train`` task.

        ℒ(θ) = mean((x − φ_θ(x))²)

    The first stage of 4DVarNet training: the prior φ_θ learns to reproduce
    clean state windows x before it is placed in a solver. The windows go in
    as ``ArrayDataset(x, x)``, so a batch is ``(x, x)`` with x of shape
    ``(B, T, N)`` (or ``(B, T, H, W)`` for a 2-D prior).

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> from vardax.adapters.pipekit_train import PriorTask
        >>> prior = vdx.BilinAEPrior1D(
        ...     state_dim=3, latent_dim=2, n_time=4, key=jax.random.PRNGKey(0)
        ... )
        >>> x = jnp.ones((2, 4, 3))
        >>> loss, metrics = PriorTask().loss_fn(prior, (x, x), None)
        >>> bool(jnp.allclose(loss, jnp.mean((x - prior(x)) ** 2)))
        True
    """

    def loss_fn(
        self,
        model: Any,
        batch: tuple[Any, Any],
        key: Any,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        """ℒ on one batch of clean windows, and ``{"loss": ℒ}`` for the logs.

        Args:
            model: The prior φ_θ being pre-trained.
            batch: ``(x, x)`` from the loop.
            key: The loop's PRNG key for this step (unused).

        Returns:
            The scalar loss and its metrics dict.
        """
        del key
        x, _ = batch
        loss = jnp.mean((x - model(x)) ** 2)
        return loss, {"loss": loss}


class AmortizedNLLTask:
    """The NLL of an amortized posterior, as a ``pipekit_train`` task.

        ℒ(ν) = −mean(log q_ν(x | y))

    Without ``observe``, the dataset rows are labelled windows
    (``ArrayDataset(batch, batch.target)``) and the loss is
    `vardax.amortized_nll_loss_fn` on each batch. With ``observe``, the rows
    are clean states x and every step simulates fresh observations
    y ~ p(y | x) from the loop's PRNG key, ``windows = observe(x, key)``,
    which is simulation-based training on an endless supply of pairs.

    Args:
        observe: Optional ``(x, key) -> Batch1D | Batch2D`` that simulates the
            observed windows of a batch of clean states.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> from vardax.adapters.pipekit_train import AmortizedNLLTask
        >>> k_enc, k_head, k_x = jax.random.split(jax.random.PRNGKey(0), 3)
        >>> model = vdx.AmortizedPosterior(
        ...     encoder=vdx.MLPObsEncoder(input_size=4, context_dim=8, key=k_enc),
        ...     head=vdx.RegressionHead(
        ...         context_dim=8, state_shape=(1, 4), key=k_head
        ...     ),
        ...     config=vdx.AmortizedConfig(head_type="regression"),
        ... )
        >>> def observe(x, key):
        ...     y = x + 0.5 * jax.random.normal(key, x.shape)
        ...     return vdx.Batch1D(input=y, mask=jnp.ones_like(y), target=x)
        >>> x = jax.random.normal(k_x, (8, 1, 4))
        >>> loss, metrics = AmortizedNLLTask(observe).loss_fn(
        ...     model, (x, x), jax.random.PRNGKey(1)
        ... )
        >>> loss.shape, list(metrics)
        ((), ['loss'])
    """

    def __init__(self, observe: Any | None = None) -> None:
        self.observe = observe

    def loss_fn(
        self,
        model: Any,
        batch: tuple[Any, Any],
        key: Any,
    ) -> tuple[Float[Array, ""], dict[str, Float[Array, ""]]]:
        """ℒ on one batch, and ``{"loss": ℒ}`` for the logs.

        Args:
            model: The amortized posterior q_ν being trained.
            batch: ``(windows, targets)`` from the loop, or ``(x, x)`` when
                ``observe`` simulates the windows.
            key: The loop's PRNG key for this step, passed to ``observe``.

        Returns:
            The scalar loss and its metrics dict.
        """
        rows, _ = batch
        windows = rows if self.observe is None else self.observe(rows, key)
        loss = amortized_nll_loss_fn(model, windows)
        return loss, {"loss": loss}
