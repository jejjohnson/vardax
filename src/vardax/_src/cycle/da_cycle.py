"""Convenience factories for ``pipekit_cycle.DACycle`` / ``SmootherCycle``.

Vardax models satisfy ``pipekit_cycle.AnalysisStep`` via ``.as_analysis_step()``.
The factories are pure glue: they take a model, a forward model and an
observation operator, and return a configured pipekit-cycle object.

Typical operational wiring:

```python
import vardax as vdx

cycle = vdx.cycle.VarDACycle(
    forward=somax_model,
    obs_op=vdx.MaskedIdentity(),
    model=vdx.IncrementalFourDVar(...),
    n_steps=24,
)
analysis, state = cycle(initial_state, da_state)
```
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


try:
    import pipekit_cycle as _pc
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "vardax.cycle requires pipekit-cycle, which is a required dependency. "
        "Reinstall vardax to pick it up."
    ) from exc

if TYPE_CHECKING:
    from pipekit_cycle import DACycle, SmootherCycle


def VarDACycle(
    forward: Any,
    obs_op: Any,
    model: Any,
    *,
    obs_source: Any | None = None,
    n_steps: int = 1,
    save_history: bool = True,
) -> DACycle:
    """Build a ``pipekit_cycle.DACycle`` from a vardax model.

        μ_x,t|t−1 = f(μ_x,t−1|t−1)
        μ_x,t|t = analysis(μ_x,t|t−1, y_t)

    Pulls ``model.as_analysis_step()`` and hands it to pipekit-cycle.
    The same orchestration code works for `OptimalInterpolation`, `ThreeDVar`,
    `StrongFourDVar`, `WeakFourDVar`, `IncrementalFourDVar`, `FourDVarNet`
    and `AmortizedPosterior`. Each call alternates forecast and analysis.

    Algorithm:
        1. Check that ``model`` exposes ``as_analysis_step``.
        2. Take the analysis step from the model.
        3. Return a ``DACycle`` that forecasts with ``forward`` and
           analyses with that step, ``n_steps`` times per call.

    Args:
        forward: Forward model f, satisfying ``pipekit_cycle.ForwardModel``.
        obs_op: Observation operator h, satisfying
            ``pipekit_cycle.ObservationOperator``.
        model: Vardax model exposing ``.as_analysis_step()``.
        obs_source: Optional ``pipekit_ops.Operator`` invoked as
            ``obs_source(step_index)`` to load observations per cycle.
            If ``None``, the analysis step is skipped and the forecast
            propagates forward.
        n_steps: Number of forecast-analysis cycles per call.
        save_history: Append ``(forecast, analysis)`` pairs to
            ``cycle.history`` each cycle.

    Returns:
        Configured ``pipekit_cycle.DACycle`` ready to call.

    Raises:
        AttributeError: If ``model`` does not expose
            ``.as_analysis_step()``.

    Examples:
        >>> import equinox as eqx
        >>> import jax, jax.numpy as jnp, lineax as lx
        >>> import vardax as vdx
        >>> class IdentityForward(eqx.Module):
        ...     dt: float = 1.0
        ...     state_signature: None = None
        ...
        ...     def step(self, state, dt):
        ...         return state
        >>> eye = lx.IdentityLinearOperator(
        ...     jax.ShapeDtypeStruct((1, 4), jnp.float32)
        ... )
        >>> oi = vdx.OptimalInterpolation(
        ...     obs_op=vdx.LinearObs(operator=eye),
        ...     prior_mean=jnp.zeros((1, 4)),
        ...     prior_cov_op=eye,
        ...     obs_cov_op=eye,
        ... )
        >>> cycle = vdx.VarDACycle(
        ...     forward=IdentityForward(),
        ...     obs_op=vdx.MaskedIdentity(),
        ...     model=oi,
        ...     n_steps=1,
        ... )
        >>> type(cycle).__name__
        'DACycle'

        With no ``obs_source`` the analysis is skipped and the forecast
        propagates; the factory records its settings.

        >>> cycle.n_steps
        1

        A model without ``as_analysis_step`` is rejected.

        >>> vdx.VarDACycle(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     forward=IdentityForward(),
        ...     obs_op=vdx.MaskedIdentity(),
        ...     model=object(),
        ... )
        Traceback (most recent call last):
        ...
        AttributeError: VarDACycle requires a model exposing `.as_analysis_step()`
    """
    if not hasattr(model, "as_analysis_step"):
        raise AttributeError(
            "VarDACycle requires a model exposing `.as_analysis_step()`; "
            f"got {type(model).__name__}."
        )
    return _pc.DACycle(
        forward_model=forward,
        obs_op=obs_op,
        analysis_step=model.as_analysis_step(),
        obs_source=obs_source,
        n_steps=n_steps,
        save_history=save_history,
    )


def VarSmootherCycle(
    forward: Any,
    obs_op: Any,
    model: Any,
    *,
    window: int,
    stride: int = 1,
    obs_source: Any | None = None,
) -> SmootherCycle:
    """Build a ``pipekit_cycle.SmootherCycle`` from a vardax model.

        μ_x,t|t−1 = f(μ_x,t−1|t−1)   for each step of a window of ``window`` steps
        μ_x,t|t = analysis(μ_x,t|t−1, y_t)   once the window's observations are in

    Retrospective windowed smoothing: each call processes ``stride``
    consecutive ``window``-step windows back to back, analysing each one
    once all of its observations are in.

    Algorithm:
        1. Check that ``model`` exposes ``as_analysis_step``.
        2. Take the analysis step from the model.
        3. Return a ``SmootherCycle`` that, per window of ``window``
           forecast steps, analyses once all observations are in.

    Args:
        forward: Forward model f.
        obs_op: Observation operator h.
        model: Vardax model exposing ``.as_analysis_step()``.
        window: Number of forecast steps per smoother window.
        stride: Number of consecutive windows processed per call (the
            windows are adjacent, not overlapping; this mirrors
            ``pipekit_cycle.SmootherCycle``).
        obs_source: Optional observation loader.

    Returns:
        Configured ``pipekit_cycle.SmootherCycle``.

    Raises:
        AttributeError: If ``model`` does not expose
            ``.as_analysis_step()``.

    Examples:
        >>> import equinox as eqx
        >>> import jax, jax.numpy as jnp, lineax as lx
        >>> import vardax as vdx
        >>> class IdentityForward(eqx.Module):
        ...     dt: float = 1.0
        ...     state_signature: None = None
        ...
        ...     def step(self, state, dt):
        ...         return state
        >>> eye = lx.IdentityLinearOperator(
        ...     jax.ShapeDtypeStruct((1, 4), jnp.float32)
        ... )
        >>> oi = vdx.OptimalInterpolation(
        ...     obs_op=vdx.LinearObs(operator=eye),
        ...     prior_mean=jnp.zeros((1, 4)),
        ...     prior_cov_op=eye,
        ...     obs_cov_op=eye,
        ... )
        >>> smoother = vdx.VarSmootherCycle(
        ...     forward=IdentityForward(),
        ...     obs_op=vdx.MaskedIdentity(),
        ...     model=oi,
        ...     window=3,
        ... )
        >>> type(smoother).__name__
        'SmootherCycle'

        A model without ``as_analysis_step`` is rejected.

        >>> vdx.VarSmootherCycle(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     forward=IdentityForward(),
        ...     obs_op=vdx.MaskedIdentity(),
        ...     model=object(),
        ...     window=3,
        ... )
        Traceback (most recent call last):
        ...
        AttributeError: VarSmootherCycle requires a model exposing `.as_analysis_step()`
    """
    if not hasattr(model, "as_analysis_step"):
        raise AttributeError(
            "VarSmootherCycle requires a model exposing `.as_analysis_step()`; "
            f"got {type(model).__name__}."
        )
    return _pc.SmootherCycle(
        forward_model=forward,
        obs_op=obs_op,
        analysis_step=model.as_analysis_step(),
        window=window,
        stride=stride,
        obs_source=obs_source,
    )
