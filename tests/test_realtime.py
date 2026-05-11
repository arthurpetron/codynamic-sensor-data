"""Tests for realtime lead/lag indicators."""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import (
    CodynamicSimulator,
    FloatTime,
    GaussianBelief,
    LinearGaussianEstimator,
    LinearGaussianModel,
    RealtimeRelation,
    realtime_lag,
)


def test_realtime_lag_labels_lagging_realtime_and_leading() -> None:
    behind = realtime_lag(FloatTime(9.949), FloatTime(10.0))
    now = realtime_lag(FloatTime(10.002), FloatTime(10.0), epsilon=0.005)
    ahead = realtime_lag(FloatTime(10.052), FloatTime(10.0))

    assert behind.relation is RealtimeRelation.LAGGING
    assert behind.label == "-0.051s"
    assert now.relation is RealtimeRelation.REALTIME
    assert now.label == "realtime"
    assert ahead.relation is RealtimeRelation.LEADING
    assert ahead.label == "+0.052s"


def test_realtime_lag_dial_value_is_centered_and_saturates() -> None:
    assert realtime_lag(FloatTime(10.0), FloatTime(10.0)).dial_value() == 0.0
    assert realtime_lag(FloatTime(10.05), FloatTime(10.0)).dial_value(0.1) == pytest.approx(0.5)
    assert realtime_lag(FloatTime(9.5), FloatTime(10.0)).dial_value(0.1) == -1.0
    assert realtime_lag(FloatTime(10.5), FloatTime(10.0)).dial_value(0.1) == 1.0
    with pytest.raises(ValueError):
        realtime_lag(FloatTime(10.0), FloatTime(10.0)).dial_value(0.0)


def test_simulator_realtime_lag_uses_latest_observation_by_default() -> None:
    model = LinearGaussianModel(
        A=np.array([[0.0]]),
        B=None,
        H=np.array([[1.0]]),
        Q_c=1e-3 * np.eye(1),
        R=1e-2 * np.eye(1),
    )
    sim = CodynamicSimulator(
        estimator=LinearGaussianEstimator(model),
        prior=GaussianBelief.zero(1),
    )
    assert sim.realtime_lag(FloatTime(1.0)) is None

    sim.ingest(FloatTime(0.949), np.array([0.0]))
    reading = sim.realtime_lag(FloatTime(1.0))

    assert reading is not None
    assert reading.label == "-0.051s"


def test_simulator_realtime_lag_accepts_future_prediction_time() -> None:
    model = LinearGaussianModel(
        A=np.array([[0.0]]),
        B=None,
        H=np.array([[1.0]]),
        Q_c=1e-3 * np.eye(1),
        R=1e-2 * np.eye(1),
    )
    sim = CodynamicSimulator(
        estimator=LinearGaussianEstimator(model),
        prior=GaussianBelief.zero(1),
    )

    reading = sim.realtime_lag(FloatTime(1.0), FloatTime(1.052))

    assert reading is not None
    assert reading.relation is RealtimeRelation.LEADING
    assert reading.label == "+0.052s"
