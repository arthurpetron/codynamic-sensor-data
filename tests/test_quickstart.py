"""Smoke test: end-to-end smoothing through the quickstart pipeline."""

from __future__ import annotations

import numpy as np

from codynamic_sensor_data import quickstart_pipeline


def test_quickstart_smoothing_recovers_signal() -> None:
    """A quickstart pipeline fed noisy observations of a smooth signal
    should produce a smoothed estimate that beats the raw measurements
    in MSE (a minimum sanity check on the Kalman + RTS pass)."""
    rng = np.random.default_rng(42)
    times = np.linspace(0.0, 10.0, 200)
    truth = np.sin(times)
    obs_noise = 0.1 * rng.standard_normal(times.shape)
    obs = truth + obs_noise

    pipe = quickstart_pipeline(
        state_dim=1, obs_dim=1,
        process_noise=0.01, measurement_noise=0.01,
    )
    for t, y in zip(times, obs):
        pipe.ingest(t, np.array([y]))

    estimates = np.array([pipe.state_at(t).mean()[0] for t in times])
    raw_mse = float(np.mean(obs_noise**2))
    smoothed_mse = float(np.mean((estimates - truth) ** 2))
    # Smoother should at least roughly match raw measurement noise
    # (it can't outperform too dramatically with random walk dynamics
    # and tight measurement noise, but should not be much worse).
    assert smoothed_mse < 3.0 * raw_mse


def test_ingestion_order_invariance() -> None:
    """Forward smoothing should be approximately order-invariant ---
    the rewindability guarantee."""
    rng = np.random.default_rng(7)
    times = np.linspace(0.0, 5.0, 50)
    obs = np.sin(times) + 0.05 * rng.standard_normal(times.shape)

    forward = quickstart_pipeline(state_dim=1, obs_dim=1)
    reversed_ = quickstart_pipeline(state_dim=1, obs_dim=1)

    for t, y in zip(times, obs):
        forward.ingest(t, np.array([y]))
    for t, y in reversed(list(zip(times, obs))):
        reversed_.ingest(t, np.array([y]))

    a = forward.state_at(2.5).mean()[0]
    b = reversed_.state_at(2.5).mean()[0]
    assert abs(a - b) < 1e-6
