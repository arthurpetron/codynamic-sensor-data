"""Canonical public use patterns.

These tests read like README examples: they exercise the stable surface
someone should be able to copy into a small application.
"""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import (
    CodynamicSimulator,
    DiscontinuityDetector,
    FloatTime,
    GaussianBelief,
    Interval,
    LinearGaussianEstimator,
    LinearGaussianModel,
    ModelAwareIntervalSheaf,
    ModeledSection,
    RealtimeRelation,
    RewindEffort,
    SampledSection,
    SensorModel,
    UncertainTime,
    quickstart_pipeline,
    realtime_lag,
)


def _integrator_sim() -> CodynamicSimulator:
    model = LinearGaussianModel(
        A=np.array([[0.0]]),
        B=np.array([[1.0]]),
        H=np.array([[1.0]]),
        Q_c=1e-6 * np.eye(1),
        R=1e-2 * np.eye(1),
    )
    return CodynamicSimulator(
        estimator=LinearGaussianEstimator(model),
        prior=GaussianBelief.zero(1, scale=1.0),
    )


def test_quickstart_pipeline_accepts_observations_controls_and_rewind_queries() -> None:
    pipe = quickstart_pipeline(
        state_dim=1,
        obs_dim=1,
        B=np.array([[1.0]]),
        process_noise=1e-6,
        measurement_noise=1e-2,
    )
    for t in [0.0, 1.0, 2.0, 3.0]:
        pipe.actuate(t, np.array([1.0]))
    pipe.ingest(0.0, np.array([0.0]))
    pipe.ingest(3.0, np.array([3.0]))

    midpoint = pipe.state_at(1.5).mean()[0]

    assert abs(midpoint - 1.5) < 0.05


def test_late_sample_creates_rewind_event_with_budgeted_present_pull() -> None:
    sim = _integrator_sim()
    sim.record_control(FloatTime(0.0), np.array([1.0]))
    sim.record_control(FloatTime(10.0), np.array([1.0]))
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="encoder")
    sim.ingest(FloatTime(10.0), np.array([10.0]), sensor_id="encoder")

    sim.ingest(FloatTime(5.0), np.array([5.0]), sensor_id="encoder")

    event = sim.rewinds[0]
    assert event.present_t == FloatTime(10.0)
    assert event.budget is not None
    assert event.budget.effort is RewindEffort.LIGHT
    assert event.budget.present_pull is not None
    assert event.budget.present_pull < 1e-2


def test_late_samples_do_not_trigger_arrival_order_discontinuity_by_default() -> None:
    sim = CodynamicSimulator(
        estimator=LinearGaussianEstimator(
            LinearGaussianModel(
                A=np.array([[0.0]]),
                B=None,
                H=np.array([[1.0]]),
                Q_c=1e-3 * np.eye(1),
                R=1e-2 * np.eye(1),
            )
        ),
        prior=GaussianBelief.zero(1),
        detectors=[DiscontinuityDetector(max_rate=1.0)],
    )
    sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="imu")
    sim.ingest(FloatTime(10.0), np.array([10.0]), sensor_id="imu")
    sim.surprisal_log.clear("imu")

    sim.ingest(FloatTime(5.0), np.array([5.0]), sensor_id="imu")

    assert len(sim.rewinds) == 1
    assert not sim.surprisal_log.is_suspect("imu")


def test_model_aware_gluing_uses_sensor_calibration_before_comparison() -> None:
    sheaf = ModelAwareIntervalSheaf(
        {
            "base_encoder": SensorModel("base_encoder", lambda t, y: np.asarray(y)),
            "offset_encoder": SensorModel(
                "offset_encoder", lambda t, y: np.asarray(y) - 10.0
            ),
        },
        tol=1e-6,
    )
    base = ModeledSection(
        "base_encoder",
        SampledSection(ts=np.array([0.0, 1.0]), ys=np.array([0.0, 1.0])),
    )
    offset = ModeledSection(
        "offset_encoder",
        SampledSection(ts=np.array([0.0, 1.0]), ys=np.array([10.0, 11.0])),
    )

    glued = sheaf.glue({Interval(0.0, 1.0): base, Interval(0.0, 1.1): offset})

    assert np.allclose(glued.section.ys, np.array([0.0, 1.0]))


def test_access_time_uncertainty_is_biased_before_receipt_and_bracketed() -> None:
    observed_t = UncertainTime.from_access_time(
        access_t=10.0,
        sigma=0.25,
        previous_t=9.6,
        next_t=10.4,
        cover_k=1.0,
    )
    lo, hi = observed_t.support()

    assert observed_t.mu < 10.0
    assert lo >= 9.6
    assert hi <= 10.0


def test_realtime_indicator_supports_text_and_dial_display() -> None:
    lagging = realtime_lag(FloatTime(9.949), FloatTime(10.0))
    realtime = realtime_lag(FloatTime(10.002), FloatTime(10.0))
    leading = realtime_lag(FloatTime(10.052), FloatTime(10.0))

    assert lagging.label == "-0.051s"
    assert realtime.relation is RealtimeRelation.REALTIME
    assert realtime.label == "realtime"
    assert leading.label == "+0.052s"
    assert leading.dial_value(span=0.1) == pytest.approx(0.52)
