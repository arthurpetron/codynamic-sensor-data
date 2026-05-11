"""Tests for late-arrival rewind events."""

from __future__ import annotations

import numpy as np

from codynamic_sensor_data import (
    CodynamicSimulator,
    DiscontinuityDetector,
    FloatTime,
    GaussianBelief,
    LinearGaussianEstimator,
    LinearGaussianModel,
    RewindEffort,
)


def _random_walk_sim(*, detectors=None) -> CodynamicSimulator:
    model = LinearGaussianModel(
        A=np.array([[0.0]]),
        B=None,
        H=np.array([[1.0]]),
        Q_c=1e-3 * np.eye(1),
        R=1e-2 * np.eye(1),
    )
    return CodynamicSimulator(
        estimator=LinearGaussianEstimator(model),
        prior=GaussianBelief.zero(1, scale=1.0),
        detectors=detectors,
    )


def test_late_observation_records_rewind_pull_at_present() -> None:
    sim = _random_walk_sim()
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    sim.ingest(FloatTime(10.0), np.array([10.0]), sensor_id="imu")

    before = sim.state_at(FloatTime(10.0)).mean().copy()
    sim.ingest(FloatTime(5.0), np.array([100.0]), sensor_id="imu")

    rewinds = sim.rewinds
    assert len(rewinds) == 1
    event = rewinds[0]
    assert event.sensor_id == "imu"
    assert event.t == FloatTime(5.0)
    assert event.present_t == FloatTime(10.0)
    assert np.allclose(event.before_present.mean(), before)
    assert not np.allclose(event.after_present.mean(), event.before_present.mean())
    assert event.budget is not None
    assert event.budget.effort is RewindEffort.HEAVY
    assert event.budget.max_iterations > 1


def test_late_observation_does_not_feed_arrival_order_detectors_by_default() -> None:
    sim = _random_walk_sim(detectors=[DiscontinuityDetector(max_rate=1.0)])
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    sim.ingest(FloatTime(10.0), np.array([10.0]), sensor_id="imu")
    sim.surprisal_log.clear("imu")

    sim.ingest(FloatTime(5.0), np.array([5.0]), sensor_id="imu")

    assert len(sim.rewinds) == 1
    assert not sim.surprisal_log.is_suspect("imu")


def test_late_observation_at_correct_value_has_near_zero_present_pull() -> None:
    sim = _random_walk_sim()
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    sim.ingest(FloatTime(10.0), np.array([10.0]), sensor_id="imu")

    sim.ingest(FloatTime(5.0), np.array([5.0]), sensor_id="imu")

    event = sim.rewinds[0]
    assert event.budget is not None
    assert event.budget.effort is RewindEffort.LIGHT
    assert event.budget.max_iterations == 1
    assert event.evidence["present_pull"] is not None
    assert event.evidence["present_pull"] < 1e-2
