"""Test the manifold protocol laws on EuclideanManifold."""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import EuclideanManifold


def test_euclidean_log_exp_identity() -> None:
    m = EuclideanManifold(3)
    rng = np.random.default_rng(0)
    base = rng.standard_normal(3)
    v = rng.standard_normal(3)
    # log(exp(base, v)) == v
    assert np.allclose(m.log(base, m.exp(base, v)), v)


def test_euclidean_exp_log_identity() -> None:
    m = EuclideanManifold(3)
    rng = np.random.default_rng(1)
    base = rng.standard_normal(3)
    target = rng.standard_normal(3)
    # exp(base, log(base, target)) == target
    assert np.allclose(m.exp(base, m.log(base, target)), target)


def test_dim_consistency() -> None:
    for n in (1, 3, 7):
        m = EuclideanManifold(n)
        assert m.dim() == n


def test_shape_validation() -> None:
    m = EuclideanManifold(3)
    with pytest.raises(ValueError):
        m.exp(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError):
        m.log(np.zeros(3), np.zeros(2))


def test_dim_must_be_positive() -> None:
    with pytest.raises(ValueError):
        EuclideanManifold(0)
    with pytest.raises(ValueError):
        EuclideanManifold(-1)
