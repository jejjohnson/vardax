"""A separable space-time basis for the model error of weak-constraint 4D-Var.

The model error of a window has C P unknowns instead of T N, and its implied
covariance Σ_η is never formed.
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float
import numpy as np

from vardax._src.errors import ConfigurationError, ShapeError


class ModelErrorBasis(eqx.Module):
    """Separable space-time basis of the model error, with a Kronecker prior.

        η(s_n, t_k) = ∑_c ∑_d χ_c(t_k) W_cd φ_d(s_n),   c = 1, …, C,   d = 1, …, P
        η = χ W Φᵀ,   W = Σ_time^½ ω Σ_space^½,   ω ~ 𝒩(0, I)
        Σ_η = (χ ⊗ Φ) (Σ_time ⊗ Σ_space) (χ ⊗ Φ)ᵀ

    The control is the whitened matrix ω, W holds the coefficients and t_k is the
    time stamp of model-error step k, so the model error after step k is
    η_k = Φ Wᵀ χ_k. Σ_time and Σ_space are the diagonal prior covariances of the
    temporal and spatial modes, and Σ_η is implied, never formed.

    Attributes:
        temporal: Temporal modes χ: column c is mode c at the T model-error steps of
            the window (e.g. a constant, or Legendre polynomials in time).
        spatial: Spatial modes Φ: column d is mode φ_d on the N grid points.
        temporal_variance: Diagonal of Σ_time.
        spatial_variance: Diagonal of Σ_space.

    Examples:
        A constant bias over a three-step window on four cells is one coefficient,
        C = P = 1, and W = 2 · 1 · 0.5 = 1:

        >>> import jax.numpy as jnp
        >>> import vardax as vdx
        >>> bias = vdx.ModelErrorBasis(
        ...     temporal=jnp.ones((3, 1)),
        ...     spatial=jnp.ones((4, 1)),
        ...     temporal_variance=jnp.ones(1),
        ...     spatial_variance=jnp.full(1, 0.25),
        ... )
        >>> bias.coefficient_shape
        (1, 1)
        >>> errors = bias.errors(jnp.full((1, 1), 2.0))
        >>> errors.shape
        (3, 4)
        >>> bool(jnp.allclose(errors, 1.0))
        True

        ``pattern`` starts from W itself, so it skips the prior scaling:

        >>> bool(jnp.allclose(bias.pattern(jnp.ones((1, 1))), errors))
        True

        A window of another length is rejected:

        >>> bias.check_steps(5)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ShapeError: model_err_basis.temporal has 3 rows but the window has 5 ...
    """

    temporal: Float[Array, "T C"]
    spatial: Float[Array, "N P"]
    temporal_variance: Float[Array, " C"]
    spatial_variance: Float[Array, " P"]

    @classmethod
    def ar1(
        cls,
        n_steps: int,
        *,
        dt: float,
        timescale: float,
        variance: float,
        spatial: Float[ArrayLike, "N P"],
        spatial_variance: Float[ArrayLike, " P"],
        n_modes: int | None = None,
    ) -> ModelErrorBasis:
        """Temporal modes and variances of a stationary AR(1) error.

            η_k = ρ η_{k−1} + ξ_k,   ρ = exp(−Δt / τ)
            (Σ_time)_kl = σ² ρ^|k − l|,   k, l = 1, …, T
            Σ_time = V Λ Vᵀ,   χ = V[:, :C],   diag(Σ_time) ← diag(Λ)[:C]

        The AR(1) process is the Ornstein–Uhlenbeck process sampled every Δt, with
        correlation time τ and marginal variance σ². χ holds the C leading
        eigenvectors of its covariance and ``temporal_variance`` their eigenvalues,
        so χ Λ χᵀ = Σ_time when C = T, and the leading C keep the fraction
        ∑_{c ≤ C} λ_c / (T σ²) of the variance. τ → 0 gives white noise,
        Σ_time = σ² I, and τ → ∞ one constant mode, the bias. Σ_time is
        decomposed once, in NumPy, because T is static.

        Args:
            n_steps: Model-error steps T of the window (its length − 1).
            dt: Step Δt between two model errors, in the units of ``timescale``;
                a Python or NumPy number, since the basis is built eagerly.
            timescale: Correlation time τ > 0; ``float("inf")`` gives a bias. A
                Python or NumPy number: the basis is not differentiable in τ.
            variance: The temporal factor σ² of the covariance, a Python or
                NumPy number. The model error at point n has variance
                Var(η_k(s_n)) = σ² (Φ Σ_space Φᵀ)_nn, so only the product of σ²
                and Σ_space has a scale: put the units on exactly one of them.
            spatial: Spatial modes Φ, one column per mode.
            spatial_variance: Diagonal of Σ_space.
            n_modes: Temporal modes C to keep, the leading ones; all T if None.

        Returns:
            A basis with χ of shape ``(T, C)`` and Σ_time of shape ``(C,)``.

        Raises:
            ConfigurationError: If ``n_steps`` or ``n_modes`` is out of range, or
                ``dt``, ``timescale`` or ``variance`` is not strictly positive.

        Examples:
            Six-hourly steps over a week with a two-day correlation time: eight of
            the 28 modes keep 91 % of the variance.

            >>> import jax.numpy as jnp
            >>> import vardax as vdx
            >>> basis = vdx.ModelErrorBasis.ar1(
            ...     28,
            ...     dt=21600.0,
            ...     timescale=172800.0,
            ...     variance=1.0,
            ...     spatial=jnp.eye(4, 2),
            ...     spatial_variance=jnp.ones(2),
            ...     n_modes=8,
            ... )
            >>> basis.temporal.shape, basis.temporal_variance.shape
            ((28, 8), (8,))
            >>> print(f"{float(basis.temporal_variance.sum()) / 28:.2f}")
            0.91

            With every mode kept, χ Λ χᵀ is the AR(1) covariance σ² ρ^|k − l|:

            >>> full = vdx.ModelErrorBasis.ar1(
            ...     5,
            ...     dt=1.0,
            ...     timescale=2.0,
            ...     variance=1.0,
            ...     spatial=jnp.ones((1, 1)),
            ...     spatial_variance=jnp.ones(1),
            ... )
            >>> chi, lam = full.temporal, full.temporal_variance
            >>> covariance = chi @ jnp.diag(lam) @ chi.T
            >>> print(f"{float(covariance[0, 1]):.4f}")  # ρ = exp(−1/2)
            0.6065
        """
        if n_steps < 1:
            raise ConfigurationError(f"n_steps must be at least 1; got {n_steps}.")
        n_modes = n_steps if n_modes is None else n_modes
        if not 1 <= n_modes <= n_steps:
            raise ConfigurationError(
                f"n_modes must be between 1 and n_steps={n_steps}; got {n_modes}."
            )
        for name, value in (
            ("dt", dt),
            ("timescale", timescale),
            ("variance", variance),
        ):
            if not value > 0:
                raise ConfigurationError(
                    f"{name} must be strictly positive; got {value}."
                )
        # ρ = exp(−Δt / τ): 0 for τ → 0, 1 for τ → ∞
        rho = float(np.exp(-dt / timescale))
        # |k − l|
        steps = np.arange(n_steps)
        lag = np.abs(np.subtract.outer(steps, steps))
        # Σ_time = σ² ρ^|k − l|, with 0⁰ = 1 on the diagonal
        covariance = variance * rho**lag
        # Σ_time = V Λ Vᵀ, eigenvalues ascending
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        # the C leading pairs, largest first
        order = np.argsort(eigenvalues)[::-1][:n_modes]
        eigenvalues = np.clip(eigenvalues[order], 0.0, None)
        eigenvectors = eigenvectors[:, order]
        # sign of each mode fixed by a non-negative first entry, which is nonzero
        # for 0 < ρ < 1 since Σ_time⁻¹ is an unreduced tridiagonal matrix
        eigenvectors = eigenvectors * np.where(eigenvectors[0] < 0.0, -1.0, 1.0)
        return cls(
            temporal=jnp.asarray(eigenvectors),
            spatial=jnp.asarray(spatial),
            temporal_variance=jnp.asarray(eigenvalues),
            spatial_variance=jnp.asarray(spatial_variance),
        )

    @property
    def coefficient_shape(self) -> tuple[int, int]:
        """``(C, P)``, the shape of ω and W."""
        return (self.temporal.shape[1], self.spatial.shape[1])

    def coefficients(self, whitened: Float[Array, "C P"]) -> Float[Array, "C P"]:
        """Scale the whitened control: W = Σ_time^½ ω Σ_space^½.

        Args:
            whitened: The whitened coefficients ω.

        Returns:
            The coefficients W.
        """
        # diag(Σ_time)^½
        temporal_scale = jnp.sqrt(self.temporal_variance)
        # diag(Σ_space)^½
        spatial_scale = jnp.sqrt(self.spatial_variance)
        # (Σ_time ⊗ Σ_space)^½ vec_r ω, elementwise because both factors are diagonal
        scale = einx.multiply("c, p -> c p", temporal_scale, spatial_scale)
        # W = Σ_time^½ ω Σ_space^½
        return scale * whitened

    def errors(self, whitened: Float[Array, "C P"]) -> Float[Array, "T N"]:
        """Model errors from the whitened control: η = χ W Φᵀ, one row per step.

        Args:
            whitened: The whitened coefficients ω.

        Returns:
            The model errors η_k of the window.
        """
        # W = Σ_time^½ ω Σ_space^½
        coefficients = self.coefficients(whitened)
        # η = χ W Φᵀ
        return self.pattern(coefficients)

    def pattern(self, coefficients: Float[Array, "C P"]) -> Float[Array, "T N"]:
        """Model errors from the coefficients themselves: η = χ W Φᵀ.

        Args:
            coefficients: The coefficients W, as ``WeakFourDVar`` returns.

        Returns:
            The model errors η_k of the window.
        """
        # η_kn = ∑_c ∑_d χ_kc W_cd φ_d(s_n)
        return einx.dot(
            "t c, c p, n p -> t n", self.temporal, coefficients, self.spatial
        )

    def check_steps(self, n_steps: int) -> None:
        """Raise unless χ has one row per model-error step.

        Args:
            n_steps: Model-error steps T of the window (its length − 1).

        Raises:
            ShapeError: If ``temporal`` has a different number of rows.
        """
        if self.temporal.shape[0] != n_steps:
            raise ShapeError(
                f"model_err_basis.temporal has {self.temporal.shape[0]} rows but "
                f"the window has {n_steps} model-error steps (its length - 1)."
            )
