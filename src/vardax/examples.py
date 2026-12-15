"""Public ``vardax.examples`` API surface — reference residuals.

Re-exports from ``vardax._src.utils.residuals`` (reference PDE residuals for
[`ResidualPenalty`][vardax.ResidualPenalty]). Notebook training goes through
pipekit-train's ``TrainingLoop`` with the tasks in ``vardax.adapters.pipekit_train``.
"""

from vardax._src.utils.residuals import (
    advection_diffusion_2d,
    navier_stokes_vorticity_2d,
)


__all__ = ["advection_diffusion_2d", "navier_stokes_vorticity_2d"]
