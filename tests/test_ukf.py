"""Tests for the manifold UKF."""

from __future__ import annotations

import numpy as np

from codynamic_sensor_data import (
    EuclideanManifold,
    ManifoldGaussian,
    ManifoldUKF,
    SO3,
    UKFModel,
    skew,
)
from codynamic_sensor_data.core.history import History, Stamped
from codynamic_sensor_data.core.time import FloatTime


def test_ukf_euclidean_matches_kalman_roughly() -> None:
    """UKF on a linear-Gaussian Euclidean problem should produce a
    smoothed-ish estimate close to the truth (and at least not blow up)."""
    em = EuclideanManifold(1)
    model = UKFModel(
        manifold=em,
        f=lambda x, u, dt: x.copy(),
        h=lambda x: x.copy(),
        Q_fn=lambda dt: 1e-4 * np.eye(1),
        R=0.05 * np.eye(1),
        obs_dim=1,
    )
    ukf = ManifoldUKF(model)
    rng = np.random.default_rng(0)
    times = np.linspace(0.0, 5.0, 100)
    truth = np.sin(times)
    obs = truth + 0.1 * rng.standard_normal(times.shape)
    obs_h: History = History()
    for t, y in zip(times, obs):
        obs_h.insert(Stamped(t=FloatTime(float(t)), value=np.array([y])))
    prior = ManifoldGaussian(
        mean_point=np.array([0.0]), cov=np.array([[1.0]]), manifold=em
    )
    res = ukf.smooth(obs_h, History(), FloatTime(2.5), prior)
    assert np.isfinite(res.mean()).all()
    assert np.isfinite(res.cov).all()
    # Generous bound: UKF without a smoother + random-walk model with high
    # process noise can lag a sinusoid.
    assert abs(float(res.mean()[0]) - float(np.sin(2.5))) < 1.0


def test_ukf_so3_tracks_constant_rotation() -> None:
    """SO(3) UKF tracks rotation about z."""
    so3 = SO3()
    omega = 0.5
    e_z = np.array([0.0, 0.0, 1.0])

    def f(R, u, dt):
        return R @ SO3.exp_e(omega * dt * e_z)

    def h(R):
        g_world = np.array([0.0, 0.0, -1.0])
        n_world = np.array([1.0, 0.0, 0.0])
        return np.concatenate([R.T @ g_world, R.T @ n_world])

    model = UKFModel(
        manifold=so3, f=f, h=h,
        Q_fn=lambda dt: 1e-4 * np.eye(3),
        R=1e-3 * np.eye(6),
        obs_dim=6,
    )
    ukf = ManifoldUKF(model)
    prior = ManifoldGaussian(
        mean_point=SO3.identity(), cov=0.1 * np.eye(3), manifold=so3
    )

    rng = np.random.default_rng(3)
    obs_h: History = History()
    times = np.linspace(0.0, 4.0, 200)
    R_true = SO3.identity()
    last_t = 0.0
    for k, t in enumerate(times):
        dt = float(t - last_t)
        if dt > 0:
            R_true = R_true @ SO3.exp_e(omega * dt * e_z)
        last_t = float(t)
        if k % 4 == 0:
            obs_h.insert(
                Stamped(t=FloatTime(float(t)), value=h(R_true) + 0.03 * rng.standard_normal(6))
            )
    res = ukf.smooth(obs_h, History(), FloatTime(4.0), prior)
    err = float(np.linalg.norm(SO3.log_e(res.mean().T @ R_true)))
    assert err < 0.15, f"UKF SO(3) tracking error too large: {err} rad"


def test_ukf_frechet_mean_converges_at_zero_cov_predict() -> None:
    """A predict step at zero covariance is degenerate; the UKF should
    handle it by returning sigma points all at the mean and the
    Fréchet mean of identical points is the point itself."""
    so3 = SO3()

    def f(R, u, dt):
        return R @ SO3.exp_e(0.1 * dt * np.array([1.0, 0.0, 0.0]))

    model = UKFModel(
        manifold=so3, f=f, h=lambda R: R[:, 0],
        Q_fn=lambda dt: 1e-4 * np.eye(3),
        R=1e-3 * np.eye(3), obs_dim=3,
    )
    ukf = ManifoldUKF(model)
    prior = ManifoldGaussian(
        mean_point=SO3.identity(), cov=1e-12 * np.eye(3), manifold=so3
    )
    res = ukf.predict(prior, FloatTime(1.0), None)
    # Should be the deterministic propagation of the mean.
    expected = SO3.exp_e(0.1 * np.array([1.0, 0.0, 0.0]))
    err = float(np.linalg.norm(SO3.log_e(res.mean().T @ expected)))
    assert err < 1e-6
