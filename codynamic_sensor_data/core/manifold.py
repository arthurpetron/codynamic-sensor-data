"""
codynamic_sensor_data.core.manifold
====================================

State spaces are not assumed to be flat.

Robotics state spaces are routinely manifolds: orientations on
:math:`SO(3)`, poses on :math:`SE(3)`, products thereof. Linear updates
do not compose correctly on these spaces, so estimators need a
:class:`Manifold` instance to lift between the manifold and its tangent
bundle.

The protocol matches the standard ``exp`` / ``log`` decomposition. For
:math:`X = \\mathbb{R}^n`, this collapses to addition and subtraction.

Algebraic laws
--------------

For all base points :math:`p \\in X` and tangent vectors :math:`v` in
the relevant tangent space:

.. math::

    \\log_p\\bigl(\\exp_p(v)\\bigr) = v
    \\qquad
    \\exp_p\\bigl(\\log_p(q)\\bigr) = q

up to numerical tolerance and within the injectivity radius. These are
codified in ``tests/test_manifold_laws.py``.
"""

from __future__ import annotations

from typing import Generic, Protocol, TypeVar, runtime_checkable

import numpy as np

__all__ = [
    "Manifold",
    "EuclideanManifold",
]

X = TypeVar("X")
V = TypeVar("V")  # tangent vector type


@runtime_checkable
class Manifold(Protocol, Generic[X, V]):
    """
    Lie-group-style manifold abstraction.

    A concrete ``Manifold[X, V]`` lifts between the manifold ``X`` and
    its tangent space ``V`` via ``exp`` / ``log``. Estimators that need
    to do arithmetic on ``X`` route everything through these maps.
    """

    def exp(self, base: X, tangent: V) -> X:
        """:math:`\\exp_{\\text{base}}(\\text{tangent})`."""
        ...

    def log(self, base: X, target: X) -> V:
        """:math:`\\log_{\\text{base}}(\\text{target})`."""
        ...

    def dim(self) -> int:
        """Tangent-space dimensionality."""
        ...


class EuclideanManifold:
    """
    Trivial manifold :math:`\\mathbb{R}^n`. ``exp`` is addition, ``log`` is
    subtraction. Provided as the default and as a sanity check on the
    protocol.
    """

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self._dim = dim

    def exp(self, base: np.ndarray, tangent: np.ndarray) -> np.ndarray:
        self._check(base, "base")
        self._check(tangent, "tangent")
        return base + tangent

    def log(self, base: np.ndarray, target: np.ndarray) -> np.ndarray:
        self._check(base, "base")
        self._check(target, "target")
        return target - base

    def dim(self) -> int:
        return self._dim

    def _check(self, v: np.ndarray, name: str) -> None:
        if v.shape != (self._dim,):
            raise ValueError(
                f"{name} has shape {v.shape}, expected ({self._dim},)"
            )
