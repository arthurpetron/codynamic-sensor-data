"""Test belief value types."""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import Delta, GaussianBelief


def test_delta_mean_is_value() -> None:
    d = Delta(value=42)
    assert d.mean() == 42


def test_gaussian_zero_factory() -> None:
    g = GaussianBelief.zero(dim=4, scale=2.0)
    assert g.dim == 4
    assert np.allclose(g.mu, np.zeros(4))
    assert np.allclose(g.cov, 2.0 * np.eye(4))


def test_gaussian_dimension_validation() -> None:
    with pytest.raises(ValueError):
        GaussianBelief(mu=np.zeros(3), cov=np.eye(2))


def test_gaussian_with_mean_preserves_cov() -> None:
    g = GaussianBelief.zero(dim=3, scale=1.5)
    g2 = g.with_mean(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(g.cov, g2.cov)
    assert np.allclose(g2.mu, [1.0, 2.0, 3.0])


def test_gaussian_mean_is_mu() -> None:
    g = GaussianBelief(mu=np.array([1.0, 2.0]), cov=np.eye(2))
    assert np.allclose(g.mean(), [1.0, 2.0])
