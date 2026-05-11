"""
codynamic_sensor_data.core.belief
==================================

``Belief[X]`` --- abstract uncertainty container over a state space ``X``.

Estimators consume and produce beliefs. Different concrete belief types
(point/Delta, Gaussian on tangent space, manifold Gaussian, particle
set, factor-graph slice) are unified by the same protocol so that
estimators can be swapped without changing the rest of the pipeline.

The single required operation is :meth:`mean` --- collapse to a point
estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

import numpy as np

__all__ = [
    "Belief",
    "Delta",
    "GaussianBelief",
    "ManifoldGaussian",
]

X = TypeVar("X")


@runtime_checkable
class Belief(Protocol, Generic[X]):
    """Abstract uncertainty container over ``X``. Beliefs are
    immutable value types; estimators *return* updated beliefs rather
    than mutating in place."""

    def mean(self) -> X:
        """Best point estimate."""
        ...


@dataclass(frozen=True)
class Delta(Generic[X]):
    """Point belief: zero uncertainty."""

    value: X

    def mean(self) -> X:
        return self.value


@dataclass(frozen=True)
class GaussianBelief:
    """
    Gaussian belief :math:`\\mathcal{N}(\\mu, \\Sigma)` on a flat
    Euclidean state space.

    For manifold-valued state, see :class:`ManifoldGaussian`.
    """

    mu: np.ndarray
    cov: np.ndarray

    def __post_init__(self) -> None:
        if self.mu.ndim != 1:
            raise ValueError(f"mu must be 1-D, got shape {self.mu.shape}")
        n = self.mu.shape[0]
        if self.cov.shape != (n, n):
            raise ValueError(f"cov must be ({n},{n}), got {self.cov.shape}")

    @property
    def dim(self) -> int:
        return self.mu.shape[0]

    def mean(self) -> np.ndarray:
        return self.mu

    @classmethod
    def zero(cls, dim: int, scale: float = 1.0) -> "GaussianBelief":
        return cls(np.zeros(dim), scale * np.eye(dim))

    def with_mean(self, mu: np.ndarray) -> "GaussianBelief":
        return GaussianBelief(mu, self.cov)

    def with_cov(self, cov: np.ndarray) -> "GaussianBelief":
        return GaussianBelief(self.mu, cov)


@dataclass(frozen=True)
class ManifoldGaussian:
    """
    Gaussian on the tangent space at a manifold point.

    The mean is a manifold element :math:`\\bar{x} \\in X` (e.g., a
    rotation matrix in :math:`SO(3)`); the covariance is on the
    tangent space :math:`T_{\\bar{x}} X`. The combination represents
    the distribution

    .. math::

        x = \\exp_{\\bar{x}}(\\delta), \\qquad
        \\delta \\sim \\mathcal{N}(0, \\Sigma).

    Notes
    -----

    * Concatenation of beliefs across estimator types is via the
      tangent space at the mean. To fuse two ``ManifoldGaussian``
      beliefs at different means, log-map one onto the other's tangent
      space first --- see ``estimation.ekf.update`` for the canonical
      pattern.
    * The ``manifold`` reference is *not* compared in equality (frozen
      dataclasses with array-valued fields are uncomparable anyway);
      it is held for the convenience of operations that need ``exp``
      and ``log``.
    """

    mean_point: Any  # manifold element X (rotation matrix, pose, ...)
    cov: np.ndarray
    manifold: Any = field(repr=False)

    def __post_init__(self) -> None:
        if self.cov.ndim != 2 or self.cov.shape[0] != self.cov.shape[1]:
            raise ValueError(
                f"cov must be square 2-D, got shape {self.cov.shape}"
            )
        if hasattr(self.manifold, "dim"):
            d = int(self.manifold.dim())
            if self.cov.shape != (d, d):
                raise ValueError(
                    f"cov must be ({d},{d}) to match manifold dim, "
                    f"got {self.cov.shape}"
                )

    @property
    def dim(self) -> int:
        return self.cov.shape[0]

    def mean(self) -> Any:
        return self.mean_point

    def with_mean(self, mean_point: Any) -> "ManifoldGaussian":
        return ManifoldGaussian(
            mean_point=mean_point, cov=self.cov, manifold=self.manifold
        )

    def with_cov(self, cov: np.ndarray) -> "ManifoldGaussian":
        return ManifoldGaussian(
            mean_point=self.mean_point, cov=cov, manifold=self.manifold
        )
