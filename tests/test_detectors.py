"""
Tests for the surprisal detectors --- CadenceMonitor and
DiscontinuityDetector.

Three layers of coverage:
1. Unit tests for each detector in isolation.
2. End-to-end test wiring detectors into a CodynamicSimulator and
   verifying that ``surprisal_log`` is populated correctly.
3. Manifold-aware: DiscontinuityDetector with a custom SO(3) geodesic
   distance, since the default L2 norm on rotation matrices is wrong.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from codynamic_sensor_data import (
    CadenceMonitor,
    CodynamicSimulator,
    DiscontinuityDetector,
    DiscontinuityDetector as _DD,  # alias for the manifold-distance test
    FloatTime,
    GaussianBelief,
    LinearGaussianEstimator,
    LinearGaussianModel,
    SO3,
    Surprisal,
    SurprisalCause,
)


# --- CadenceMonitor: observe (retrospective) -----------------------------


def test_cadence_monitor_first_sample_emits_nothing() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    out = cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    assert out is None


def test_cadence_monitor_within_gap_emits_nothing() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    out = cm.observe(FloatTime(0.5), np.array([0.0]), "imu")
    assert out is None


def test_cadence_monitor_gap_exceeded_emits_unresponsive() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    out = cm.observe(FloatTime(2.5), np.array([0.0]), "imu")
    assert out is not None
    assert isinstance(out, Surprisal)
    assert out.cause is SurprisalCause.UNRESPONSIVE
    assert out.sensor_id == "imu"
    assert out.evidence["gap"] == pytest.approx(2.5)
    assert out.evidence["max_gap"] == 1.0


def test_cadence_monitor_per_sensor_state() -> None:
    """Two sensors should be tracked independently."""
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    cm.observe(FloatTime(0.0), np.array([0.0]), "camera")
    # imu observed every 0.5s --- never trips
    assert cm.observe(FloatTime(0.5), np.array([0.0]), "imu") is None
    # camera silent for 2s --- trips
    out = cm.observe(FloatTime(2.0), np.array([0.0]), "camera")
    assert out is not None and out.sensor_id == "camera"


def test_cadence_monitor_sensor_ids_whitelist() -> None:
    """A whitelist limits which sensors are watched."""
    cm = CadenceMonitor(max_gap=1.0, sensor_ids=["imu"])
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    cm.observe(FloatTime(0.0), np.array([0.0]), "camera")
    # camera isn't tracked: even a 5s gap returns None.
    assert cm.observe(FloatTime(5.0), np.array([0.0]), "camera") is None
    # imu is tracked: 5s gap trips.
    out = cm.observe(FloatTime(5.0), np.array([0.0]), "imu")
    assert out is not None


def test_cadence_monitor_reset_specific() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    cm.observe(FloatTime(0.0), np.array([0.0]), "camera")
    cm.reset("imu")
    # imu's last-seen is gone; the next imu sample is treated as the first.
    assert cm.observe(FloatTime(10.0), np.array([0.0]), "imu") is None
    # camera still has state.
    out = cm.observe(FloatTime(10.0), np.array([0.0]), "camera")
    assert out is not None


def test_cadence_monitor_reset_all() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    cm.observe(FloatTime(0.0), np.array([0.0]), "camera")
    cm.reset()
    assert cm.observe(FloatTime(10.0), np.array([0.0]), "imu") is None
    assert cm.observe(FloatTime(10.0), np.array([0.0]), "camera") is None


def test_cadence_monitor_rejects_nonpositive_max_gap() -> None:
    with pytest.raises(ValueError):
        CadenceMonitor(max_gap=0.0)
    with pytest.raises(ValueError):
        CadenceMonitor(max_gap=-1.0)


def test_cadence_monitor_does_not_trip_at_nominal_cadence_with_float_jitter() -> None:
    """At a nominal cadence (e.g. 20 Hz), timestamp arithmetic produces
    gaps that are 0.05 + O(1e-17). The monitor must absorb that jitter
    and not flag the sample. Regression for the head-IMU example."""
    cm = CadenceMonitor(max_gap=0.05)
    fs = 20.0
    N = 100
    events_seen = []
    for k in range(N):
        t = FloatTime(k / fs)
        out = cm.observe(t, np.array([0.0]), "imu")
        if out is not None:
            events_seen.append(out)
    assert events_seen == [], (
        f"CadenceMonitor false-tripped {len(events_seen)} times at nominal "
        f"cadence due to float jitter"
    )


# --- CadenceMonitor: tick (prospective) ----------------------------------


def test_cadence_monitor_tick_no_history() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    assert cm.tick(FloatTime(5.0), "imu") is None


def test_cadence_monitor_tick_within_gap() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    assert cm.tick(FloatTime(0.5), "imu") is None


def test_cadence_monitor_tick_exceeded() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    out = cm.tick(FloatTime(2.5), "imu")
    assert out is not None
    assert out.evidence["prospective"] is True


def test_cadence_monitor_tick_does_not_mutate_state() -> None:
    """tick() is idempotent --- calling it twice gives the same answer
    and doesn't alter what observe() sees next."""
    cm = CadenceMonitor(max_gap=1.0)
    cm.observe(FloatTime(0.0), np.array([0.0]), "imu")
    out1 = cm.tick(FloatTime(2.0), "imu")
    out2 = cm.tick(FloatTime(2.0), "imu")
    assert out1 is not None and out2 is not None
    assert out1.evidence["gap"] == out2.evidence["gap"]


# --- DiscontinuityDetector ----------------------------------------------


def test_discontinuity_first_sample_no_event() -> None:
    dd = DiscontinuityDetector(max_rate=10.0)
    assert dd.observe(FloatTime(0.0), np.array([0.0, 0.0, 0.0]), "imu") is None


def test_discontinuity_within_rate_no_event() -> None:
    dd = DiscontinuityDetector(max_rate=10.0)
    dd.observe(FloatTime(0.0), np.array([0.0]), "imu")
    out = dd.observe(FloatTime(1.0), np.array([5.0]), "imu")
    assert out is None  # rate = 5 < 10


def test_discontinuity_exceeds_rate_emits_event() -> None:
    dd = DiscontinuityDetector(max_rate=10.0)
    dd.observe(FloatTime(0.0), np.array([0.0]), "imu")
    out = dd.observe(FloatTime(0.1), np.array([5.0]), "imu")
    # rate = |5-0| / 0.1 = 50 > 10
    assert out is not None
    assert isinstance(out, Surprisal)
    assert out.cause is SurprisalCause.DISCONTINUOUS
    assert out.sensor_id == "imu"
    assert out.evidence["rate"] == pytest.approx(50.0)
    assert out.evidence["max_rate"] == 10.0


def test_discontinuity_zero_dt_uses_epsilon() -> None:
    """Two samples at the same timestamp should not divide by zero;
    epsilon_dt clamps the divisor."""
    dd = DiscontinuityDetector(max_rate=1.0, epsilon_dt=1e-9)
    dd.observe(FloatTime(1.0), np.array([0.0]), "imu")
    out = dd.observe(FloatTime(1.0), np.array([1.0]), "imu")
    # rate = 1.0 / 1e-9 = 1e9, certainly above max_rate = 1.0
    assert out is not None
    assert math.isfinite(out.evidence["rate"])
    assert out.evidence["dt"] == pytest.approx(1e-9)


def test_discontinuity_so3_geodesic_distance() -> None:
    """For SO(3) state, supply a geodesic distance.

    Two rotations close in geodesic distance should NOT trip even if
    the matrix-element L2 norm is large; conversely, a 90-degree jump
    should trip."""
    so3 = SO3()

    def so3_geodesic(R_a: np.ndarray, R_b: np.ndarray) -> float:
        return float(np.linalg.norm(SO3.log_e(R_a.T @ R_b)))

    dd = DiscontinuityDetector(max_rate=5.0, distance=so3_geodesic)

    R0 = SO3.identity()
    R_small = SO3.exp_e(np.array([0.0, 0.0, 0.05]))  # 0.05 rad
    R_big = SO3.exp_e(np.array([0.0, 0.0, np.pi / 2]))  # pi/2 rad

    dd.observe(FloatTime(0.0), R0, "head_imu")
    # 0.05 rad in 0.1 s = 0.5 rad/s, below max_rate=5.0
    out_small = dd.observe(FloatTime(0.1), R_small, "head_imu")
    assert out_small is None

    # Reset and try a big jump.
    dd.reset("head_imu")
    dd.observe(FloatTime(0.0), R0, "head_imu")
    # pi/2 rad in 0.1 s = 15.7 rad/s, above max_rate=5.0
    out_big = dd.observe(FloatTime(0.1), R_big, "head_imu")
    assert out_big is not None
    assert out_big.cause is SurprisalCause.DISCONTINUOUS


def test_discontinuity_sensor_ids_whitelist() -> None:
    dd = DiscontinuityDetector(max_rate=10.0, sensor_ids=["imu"])
    # Camera samples ignored.
    dd.observe(FloatTime(0.0), np.array([0.0]), "camera")
    out = dd.observe(FloatTime(0.001), np.array([1000.0]), "camera")
    assert out is None  # ignored, not tracked
    # IMU tracked.
    dd.observe(FloatTime(0.0), np.array([0.0]), "imu")
    out = dd.observe(FloatTime(0.001), np.array([1000.0]), "imu")
    assert out is not None


def test_discontinuity_reset() -> None:
    dd = DiscontinuityDetector(max_rate=10.0)
    dd.observe(FloatTime(0.0), np.array([0.0]), "imu")
    dd.reset("imu")
    # First sample after reset never trips.
    out = dd.observe(FloatTime(0.001), np.array([1000.0]), "imu")
    assert out is None


def test_discontinuity_rejects_nonpositive_max_rate() -> None:
    with pytest.raises(ValueError):
        DiscontinuityDetector(max_rate=0.0)


def test_discontinuity_rejects_nonpositive_epsilon_dt() -> None:
    with pytest.raises(ValueError):
        DiscontinuityDetector(max_rate=1.0, epsilon_dt=0.0)


# --- Integration: simulator + detectors → surprisal_log -----------------


def _trivial_sim_with_detectors(detectors: list) -> CodynamicSimulator:
    """Cheap 1-D random-walk simulator used as the target for the
    integration tests --- the detectors are doing the work, the
    estimator is incidental."""
    model = LinearGaussianModel(
        A=np.array([[0.0]]),
        B=None,
        H=np.array([[1.0]]),
        Q_c=1e-3 * np.eye(1),
        R=1e-2 * np.eye(1),
    )
    estimator = LinearGaussianEstimator(model)
    prior = GaussianBelief.zero(dim=1, scale=1.0)
    return CodynamicSimulator(
        estimator=estimator, prior=prior, detectors=detectors
    )


def test_simulator_records_unresponsive_from_cadence_monitor() -> None:
    cm = CadenceMonitor(max_gap=0.5)
    sim = _trivial_sim_with_detectors(detectors=[cm])
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    # Long gap.
    sim.ingest(FloatTime(2.0), np.array([0.0]), sensor_id="imu")
    log = sim.surprisal_log
    assert log.is_suspect("imu")
    assert "imu" in log.all_suspect()
    causes = [s.cause for s in log.for_sensor("imu")]
    assert SurprisalCause.UNRESPONSIVE in causes


def test_simulator_records_discontinuous_from_discontinuity_detector() -> None:
    dd = DiscontinuityDetector(max_rate=10.0)
    sim = _trivial_sim_with_detectors(detectors=[dd])
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    sim.ingest(FloatTime(0.01), np.array([5.0]), sensor_id="imu")  # rate=500
    log = sim.surprisal_log
    assert log.is_suspect("imu")
    causes = [s.cause for s in log.for_sensor("imu")]
    assert SurprisalCause.DISCONTINUOUS in causes


def test_simulator_records_both_kinds_of_surprisal() -> None:
    """Both detectors run on every ingest; both can fire on the same
    sensor."""
    cm = CadenceMonitor(max_gap=0.5)
    dd = DiscontinuityDetector(max_rate=10.0)
    sim = _trivial_sim_with_detectors(detectors=[cm, dd])
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    # Big gap AND big jump.
    sim.ingest(FloatTime(5.0), np.array([1000.0]), sensor_id="imu")
    log = sim.surprisal_log
    causes = {s.cause for s in log.for_sensor("imu")}
    assert SurprisalCause.UNRESPONSIVE in causes
    assert SurprisalCause.DISCONTINUOUS in causes


def test_simulator_clean_data_records_no_surprisal() -> None:
    cm = CadenceMonitor(max_gap=1.0)
    dd = DiscontinuityDetector(max_rate=10.0)
    sim = _trivial_sim_with_detectors(detectors=[cm, dd])
    for k in range(10):
        sim.ingest(FloatTime(0.1 * k), np.array([0.05 * k]), sensor_id="imu")
    assert not sim.surprisal_log.is_suspect("imu")


def test_simulator_no_detectors_produces_no_auto_surprisal() -> None:
    """Detectors are opt-in --- a simulator built without them should
    have an empty surprisal log no matter what we ingest."""
    sim = _trivial_sim_with_detectors(detectors=[])
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    sim.ingest(FloatTime(100.0), np.array([1e9]), sensor_id="imu")
    assert not sim.surprisal_log.is_suspect("imu")
