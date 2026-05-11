"""Tests for ManifoldGaussian and the Manifold-aware EKF on SO(3).

Convention notes
----------------
We use **right-trivialization (body frame)** for tangent vectors:
``manifold.exp(R, delta) = R @ exp_e(delta)``. Under this convention,
for a measurement function :math:`h(R) = R^T v` with :math:`v` fixed
in the world frame,

.. math::

   h(R \\exp([\\delta]_\\times)) = \\exp(-[\\delta]_\\times)\\, R^T v
                                  \\approx R^T v + [R^T v]_\\times \\delta,

so :math:`H = +[v_{\\text{body}}]_\\times`. **A common sign error is
to use** :math:`-[v_{\\text{body}}]_\\times`; that flips the Kalman
gain and drives the filter toward the antipodal rotation. The tests
below use the correct positive sign.

For body-frame propagation :math:`f(R) = R \\exp([\\omega\\,dt]_\\times)`,
a right-perturbation gives

.. math::

   f(R \\exp([\\delta]_\\times)) = R \\exp([\\omega\\,dt]_\\times)
       \\exp(\\mathrm{Ad}_{\\exp(-[\\omega\\,dt]_\\times)} [\\delta]_\\times),

so :math:`F = \\mathrm{Ad}_{\\exp(-\\omega\\,dt)} = \\exp(-[\\omega\\,dt]_\\times)`
(since for SO(3), :math:`\\mathrm{Ad}_R = R`).
"""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import (
    EKFModel,
    ManifoldEKF,
    ManifoldGaussian,
    SO3,
    skew,
)
from codynamic_sensor_data.core.history import History, Stamped
from codynamic_sensor_data.core.time import FloatTime


def test_manifold_gaussian_dim_validation() -> None:
    so3 = SO3()
    R = SO3.identity()
    cov = 0.01 * np.eye(3)
    g = ManifoldGaussian(mean_point=R, cov=cov, manifold=so3)
    assert g.dim == 3
    with pytest.raises(ValueError):
        ManifoldGaussian(mean_point=R, cov=0.01 * np.eye(4), manifold=so3)


def test_manifold_gaussian_with_mean_with_cov() -> None:
    so3 = SO3()
    g = ManifoldGaussian(
        mean_point=SO3.identity(), cov=0.01 * np.eye(3), manifold=so3
    )
    R2 = SO3.exp_e(np.array([0.1, 0.2, 0.3]))
    g2 = g.with_mean(R2)
    assert np.allclose(g2.cov, g.cov)
    assert np.allclose(g2.mean(), R2)


def _euclidean_ekf_smoothing_problem():
    """Pure Euclidean: f(x,u,dt) = x; h(x) = x. Used to verify EKF on
    EuclideanManifold reduces to a sensible Kalman."""
    from codynamic_sensor_data import EuclideanManifold

    em = EuclideanManifold(1)
    model = EKFModel(
        manifold=em,
        f=lambda x, u, dt: x.copy(),
        h=lambda x: x.copy(),
        F_jac=lambda x, u, dt: np.eye(1),
        H_jac=lambda x: np.eye(1),
        Q_fn=lambda dt: 1e-4 * np.eye(1),
        R=0.05 * np.eye(1),
        obs_dim=1,
    )
    return ManifoldEKF(model), em


def test_ekf_euclidean_smoothing_does_not_blow_up() -> None:
    """EKF over Euclidean R^1 with random walk dynamics: smoother runs
    cleanly and tracks a sinusoid roughly."""
    ekf, em = _euclidean_ekf_smoothing_problem()
    rng = np.random.default_rng(0)
    obs_h: History = History()
    ctrl_h: History = History()
    times = np.linspace(0.0, 5.0, 100)
    truth = np.sin(times)
    obs = truth + 0.1 * rng.standard_normal(times.shape)
    for t, y in zip(times, obs):
        obs_h.insert(Stamped(t=FloatTime(t), value=np.array([y])))
    prior = ManifoldGaussian(
        mean_point=np.array([0.0]), cov=np.array([[1.0]]), manifold=em
    )
    smoothed = ekf.smooth(obs_h, ctrl_h, FloatTime(2.5), prior)
    err = abs(float(smoothed.mean()[0]) - float(np.sin(2.5)))
    assert err < 0.5  # generous; the point is "no NaN, no explosion"


def test_ekf_historical_query_uses_control_active_at_query_interval() -> None:
    """A past query must not be propagated with a future control value."""
    from codynamic_sensor_data import EuclideanManifold

    em = EuclideanManifold(1)
    model = EKFModel(
        manifold=em,
        f=lambda x, u, dt: x + (0.0 if u is None else float(u[0])) * dt,
        h=lambda x: x.copy(),
        F_jac=lambda x, u, dt: np.eye(1),
        H_jac=lambda x: np.eye(1),
        Q_fn=lambda dt: 1e-9 * np.eye(1),
        R=1e-3 * np.eye(1),
        obs_dim=1,
    )
    ekf = ManifoldEKF(model)
    controls: History = History()
    controls.insert(Stamped(t=FloatTime(0.0), value=np.array([0.0])))
    controls.insert(Stamped(t=FloatTime(2.0), value=np.array([10.0])))
    prior = ManifoldGaussian(
        mean_point=np.array([0.0]), cov=np.array([[1.0]]), manifold=em
    )

    queried = ekf.smooth(History(), controls, FloatTime(1.0), prior)
    assert abs(float(queried.mean()[0])) < 1e-9


def test_ekf_so3_tracks_constant_rotation() -> None:
    """Constant body-frame rotation about the z-axis with stacked
    gravity + 'north' measurements. The smoother should recover the
    end-time rotation to within a few degrees.

    Uses the *correct* right-perturbation Jacobians (see module
    docstring): :math:`F = \\exp(-\\omega\\,dt\\,e_z)` and
    :math:`H = [+[g_b]_\\times; +[n_b]_\\times]`.
    """
    so3 = SO3()
    omega = 0.5  # rad/s
    e_z = np.array([0.0, 0.0, 1.0])

    def f(R, u, dt):
        return R @ SO3.exp_e(omega * dt * e_z)

    def F(R, u, dt):
        # Body-frame propagation Jacobian: Ad_{exp(-omega*dt*e_z)} = exp(-omega*dt*e_z).
        return SO3.exp_e(-omega * dt * e_z)

    def h(R):
        # Measure gravity + a magnetic-north reference, both in body frame.
        g_world = np.array([0.0, 0.0, -1.0])
        n_world = np.array([1.0, 0.0, 0.0])
        return np.concatenate([R.T @ g_world, R.T @ n_world])

    def H(R):
        # H_i = +[v_body_i]_x (right-perturbation; see module docstring).
        g_body = R.T @ np.array([0.0, 0.0, -1.0])
        n_body = R.T @ np.array([1.0, 0.0, 0.0])
        return np.vstack([skew(g_body), skew(n_body)])

    model = EKFModel(
        manifold=so3,
        f=f, h=h, F_jac=F, H_jac=H,
        Q_fn=lambda dt: 1e-4 * np.eye(3),
        R=1e-3 * np.eye(6),
        obs_dim=6,
    )
    ekf = ManifoldEKF(model)
    prior = ManifoldGaussian(
        mean_point=SO3.identity(), cov=0.1 * np.eye(3), manifold=so3
    )

    rng = np.random.default_rng(1)
    obs_h: History = History()
    ctrl_h: History = History()

    times = np.linspace(0.0, 4.0, 200)
    R_true = SO3.identity()
    last_t = 0.0
    obs_step = 4
    for k, t in enumerate(times):
        dt = float(t - last_t)
        if dt > 0:
            R_true = R_true @ SO3.exp_e(omega * dt * e_z)
        last_t = float(t)
        if k % obs_step == 0:
            y = h(R_true) + 0.03 * rng.standard_normal(6)
            obs_h.insert(Stamped(t=FloatTime(float(t)), value=y))

    smoothed = ekf.smooth(obs_h, ctrl_h, FloatTime(4.0), prior)
    err = float(np.linalg.norm(SO3.log_e(smoothed.mean().T @ R_true)))
    assert err < 0.1, f"SO(3) tracking error too large: {err} rad"


def test_ekf_so3_order_invariance() -> None:
    """Ingestion-order independence on SO(3): smoothing the same
    observations forward vs reversed should give the same answer."""
    so3 = SO3()
    e_z = np.array([0.0, 0.0, 1.0])
    omega = 0.3

    def f(R, u, dt): return R @ SO3.exp_e(omega * dt * e_z)
    def F(R, u, dt): return SO3.exp_e(-omega * dt * e_z)

    def h(R):
        return R.T @ np.array([0.0, 0.0, -1.0])

    def H(R):
        return skew(R.T @ np.array([0.0, 0.0, -1.0]))

    model = EKFModel(
        manifold=so3, f=f, h=h, F_jac=F, H_jac=H,
        Q_fn=lambda dt: 1e-4 * np.eye(3),
        R=1e-3 * np.eye(3), obs_dim=3,
    )
    ekf = ManifoldEKF(model)
    prior = ManifoldGaussian(
        mean_point=SO3.identity(), cov=0.05 * np.eye(3), manifold=so3
    )

    rng = np.random.default_rng(2)
    times = np.linspace(0.0, 2.0, 50)
    R_true = SO3.identity()
    samples = []
    last_t = 0.0
    for t in times:
        dt = float(t - last_t)
        if dt > 0:
            R_true = R_true @ SO3.exp_e(omega * dt * e_z)
        last_t = float(t)
        samples.append((float(t), h(R_true) + 0.02 * rng.standard_normal(3)))

    h_fwd: History = History()
    h_rev: History = History()
    for t, y in samples:
        h_fwd.insert(Stamped(t=FloatTime(t), value=y))
    for t, y in reversed(samples):
        h_rev.insert(Stamped(t=FloatTime(t), value=y))

    sm_fwd = ekf.smooth(h_fwd, History(), FloatTime(1.0), prior)
    sm_rev = ekf.smooth(h_rev, History(), FloatTime(1.0), prior)
    err = float(np.linalg.norm(SO3.log_e(sm_fwd.mean().T @ sm_rev.mean())))
    assert err < 1e-3, f"order variance: {err} rad"
