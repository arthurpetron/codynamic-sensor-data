"""
Test the control-input pathway through the optimal-control smoother.

Architectural commitment under test: "the smoother integrates known
control inputs against sensor observations into one belief trajectory."
A simple integrator system :math:`\\dot{x} = u` driven by a known
constant ``u`` should be tracked closely by the smoother given even
sparse, noisy observations of ``x``.
"""

from __future__ import annotations

import numpy as np

from codynamic_sensor_data import (
    CodynamicSimulator,
    FloatTime,
    GaussianBelief,
    LinearGaussianEstimator,
    LinearGaussianModel,
)


def _build_integrator_sim() -> CodynamicSimulator:
    """Pure integrator: x_dot = u + w, y = x + v.

    Continuous A=0, B=1, so discretized F=I and Bd=dt --- the cleanest
    test of "does the control input matrix B actually propagate?".
    """
    model = LinearGaussianModel(
        A=np.array([[0.0]]),
        B=np.array([[1.0]]),
        H=np.array([[1.0]]),
        Q_c=1e-6 * np.eye(1),
        R=1e-2 * np.eye(1),
    )
    estimator = LinearGaussianEstimator(model)
    prior = GaussianBelief(mu=np.array([0.0]), cov=np.array([[1.0]]))
    return CodynamicSimulator(estimator=estimator, prior=prior)


def test_smoother_tracks_known_control_input() -> None:
    """Constant unit control over [0, 5]: smoother should track x(t)=t."""
    rng = np.random.default_rng(0)
    times = np.linspace(0.0, 5.0, 51)
    u_true = 1.0

    sim = _build_integrator_sim()
    for t in times:
        sim.record_control(FloatTime(t), np.array([u_true]))
    for i in range(0, len(times), 10):
        truth = u_true * times[i]
        sim.ingest(
            FloatTime(times[i]),
            np.array([truth + 0.05 * rng.standard_normal()]),
        )

    # At an observation time near the end, error should be small.
    est_end = sim.state_at(FloatTime(5.0)).mean()[0]
    assert abs(est_end - 5.0) < 0.1, (
        f"Smoother failed to track control-driven ramp: "
        f"truth=5.0, est={est_end}"
    )


def test_smoother_without_control_does_not_drift() -> None:
    """Zero control input: state should stay near zero."""
    rng = np.random.default_rng(1)
    times = np.linspace(0.0, 5.0, 51)

    sim = _build_integrator_sim()
    for t in times:
        sim.record_control(FloatTime(t), np.array([0.0]))
    for i in range(0, len(times), 5):
        sim.ingest(FloatTime(times[i]), np.array([0.05 * rng.standard_normal()]))

    est_end = sim.state_at(FloatTime(5.0)).mean()[0]
    assert abs(est_end) < 0.1, (
        f"Zero-control smoother drifted: est={est_end}"
    )


def test_control_input_step_change() -> None:
    """Control switches from 0 to 1 at t=2.5; smoother should bend at the kink."""
    rng = np.random.default_rng(2)
    times = np.linspace(0.0, 5.0, 51)
    sim = _build_integrator_sim()

    for t in times:
        u = 0.0 if t < 2.5 else 1.0
        sim.record_control(FloatTime(t), np.array([u]))
    for i in range(0, len(times), 5):
        truth = 0.0 if times[i] < 2.5 else (times[i] - 2.5)
        sim.ingest(
            FloatTime(times[i]),
            np.array([truth + 0.05 * rng.standard_normal()]),
        )

    # Before kink: near zero.
    est_pre = sim.state_at(FloatTime(2.0)).mean()[0]
    # After kink, end of window: ramp from 2.5 to 5.0 with slope 1 -> 2.5.
    est_post = sim.state_at(FloatTime(5.0)).mean()[0]
    assert abs(est_pre) < 0.2, f"pre-kink est={est_pre}"
    assert abs(est_post - 2.5) < 0.2, f"post-kink est={est_post}"


def test_mid_interval_query_uses_active_control() -> None:
    """A query between events should propagate under the active control.

    This is the physical-admissibility case: with x_dot = u and u = 1,
    the midpoint of [0, 10] is x = 5, not the previous event state.
    """
    sim = _build_integrator_sim()
    sim.record_control(FloatTime(0.0), np.array([1.0]))
    sim.record_control(FloatTime(10.0), np.array([1.0]))

    est_mid = sim.state_at(FloatTime(5.0)).mean()[0]
    assert abs(est_mid - 5.0) < 1e-6, f"mid-interval est={est_mid}"
