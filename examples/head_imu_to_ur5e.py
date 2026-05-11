"""
Head-IMU-to-UR5e teleoperation (SO(3))
=======================================

End-to-end demonstration of the library on a real-shape problem:
estimate the orientation :math:`R \\in SO(3)` of a head-worn 9-axis
IMU and command a UR5e wrist orientation that follows roll and pitch
but spring-backs yaw toward zero.

Pipeline
--------

State :math:`R \\in SO(3)` (head-fixed body frame in world frame).
Three streams flow through the :class:`CodynamicSimulator`:

* gyroscope :math:`\\omega_b \\in \\mathbb{R}^3`       (control / propagation)
* accelerometer + magnetometer  :math:`y \\in \\mathbb{R}^6`  (observation)
* detectors                                          (surprisal stream)

Predict step (right-trivialized):

.. math::  R_{k+1} = R_k \\exp([\\omega_{b,k}\\,dt]_\\times)

Measurement model (gravity + a normalized magnetic-north reference):

.. math::  h(R) = \\begin{bmatrix} R^T g_w \\\\ R^T m_w \\end{bmatrix},
           \\qquad
           H = \\begin{bmatrix} [g_b]_\\times \\\\ [m_b]_\\times \\end{bmatrix}

Note the **positive** sign on the skew-symmetric blocks --- this is
required by the right-trivialization (body-frame) perturbation
convention; using :math:`-[v_b]_\\times` flips the Kalman gain and
drives the filter to the antipodal rotation. See the docstring of
``tests/test_ekf.py`` for the derivation.

Control law (spring-back yaw)
-----------------------------

The TCP target rotation :math:`R_u` is obtained by damping the yaw
component of :math:`\\log R_{\\hat{}}` in the tangent at identity:

.. math::

   \\xi = \\log R_{\\hat{}} \\in \\mathfrak{so}(3)
   \\;\\;\\Rightarrow\\;\\;
   \\xi_u = (\\xi_x,\\, \\xi_y,\\, (1-k)\\xi_z)
   \\;\\;\\Rightarrow\\;\\;
   R_u = \\exp(\\xi_u).

This is geometrically clean (no gimbal-lock pathologies on the
roll-pitch axes) and reduces to the linear spring-back used in
``head_imu_to_arm.py`` when rotations are small.

Detectors
---------

* :class:`CadenceMonitor` --- ``max_gap = 0.05 s`` for a 20 Hz IMU.
* :class:`DiscontinuityDetector` --- ``max_rate = 20 rad/s``, with a
  custom SO(3) geodesic distance (the default L2-of-matrix-elements
  distance is meaningless for rotations).

If the IMU stops updating or jumps unphysically, the corresponding
:class:`Surprisal` event lands in ``sim.surprisal_log`` and the
example simply prints it. A real system would gate UR5e commands on
``log.is_suspect("head_imu")``.

Hardware bindings
-----------------

``read_imu()`` and ``send_to_ur5e()`` are stubs --- swap them for the
real RTDE / URScript / serial drivers from the
``codynamic_head_imu_to_UR5e_sim`` repo.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from codynamic_sensor_data import (
    CadenceMonitor,
    CodynamicSimulator,
    DiscontinuityDetector,
    EKFModel,
    FloatTime,
    ManifoldEKF,
    ManifoldGaussian,
    SO3,
    skew,
)


# --- Measurement model ---------------------------------------------------

# Reference vectors in world frame.
G_WORLD = np.array([0.0, 0.0, -9.81])           # gravity (m/s^2)
M_WORLD = np.array([1.0, 0.0, 0.0])             # normalized magnetic-north

# Measurement noise: 1-sigma ~ 0.05 m/s^2 on accel block, 0.02 on mag block.
R_NOISE = np.diag([0.05**2] * 3 + [0.02**2] * 3)

# Process noise on the body-frame angular perturbation, per second.
Q_DENSITY = (0.05) ** 2   # (rad/s)^2 / s


def f_dynamics(R: np.ndarray, u: np.ndarray | None, dt: float) -> np.ndarray:
    r"""Body-frame propagation: :math:`R_{k+1} = R_k\,\exp([\omega_b\,dt]_\times)`."""
    if u is None or dt <= 0.0:
        return R
    return R @ SO3.exp_e(u * dt)


def F_jac(R: np.ndarray, u: np.ndarray | None, dt: float) -> np.ndarray:
    r"""Right-perturbation Jacobian of the body-frame propagation:
    :math:`F = \mathrm{Ad}_{\exp(-\omega_b\,dt)} = \exp(-\omega_b\,dt)`."""
    if u is None or dt <= 0.0:
        return np.eye(3)
    return SO3.exp_e(-u * dt)


def h_measure(R: np.ndarray) -> np.ndarray:
    r"""Stacked gravity and magnetic-north measurements in body frame."""
    return np.concatenate([R.T @ G_WORLD, R.T @ M_WORLD])


def H_jac(R: np.ndarray) -> np.ndarray:
    r"""Right-perturbation measurement Jacobian: :math:`H = [+[g_b]_\times;\,+[m_b]_\times]`."""
    g_b = R.T @ G_WORLD
    m_b = R.T @ M_WORLD
    return np.vstack([skew(g_b), skew(m_b)])


def Q_fn(dt: float) -> np.ndarray:
    return Q_DENSITY * dt * np.eye(3)


# --- Control law ---------------------------------------------------------


def control_law_springback_yaw(
    R_hat: np.ndarray,
    yaw_spring_k: float = 0.2,
) -> np.ndarray:
    r"""Spring-back yaw in the tangent at identity.

    Returns a target rotation matrix :math:`R_u` such that the head's
    roll and pitch pass through unchanged but its yaw is pulled
    toward zero with gain ``yaw_spring_k``.
    """
    xi = SO3.log_e(R_hat)
    xi_u = np.array([xi[0], xi[1], (1.0 - yaw_spring_k) * xi[2]])
    return SO3.exp_e(xi_u)


# --- SO(3) geodesic distance (for the discontinuity detector) -----------


def so3_geodesic(R_a: np.ndarray, R_b: np.ndarray) -> float:
    return float(np.linalg.norm(SO3.log_e(R_a.T @ R_b)))


# --- Pipeline factory ----------------------------------------------------


def build_simulator(
    *,
    initial_uncertainty_rad: float = 0.1,
    max_gap_s: float = 0.05,
    max_rate_rad_per_s: float = 20.0,
) -> CodynamicSimulator:
    r"""Wire the manifold EKF, prior, and detectors into a simulator.

    Parameters
    ----------
    initial_uncertainty_rad : float
        Standard deviation of the initial right-perturbation belief,
        in radians per axis.
    max_gap_s : float
        Inter-sample gap above which the cadence monitor records an
        :class:`SurprisalCause.UNRESPONSIVE` event. Default 0.05 s
        corresponds to 20 Hz IMU.
    max_rate_rad_per_s : float
        Geodesic angular rate above which the discontinuity detector
        records an :class:`SurprisalCause.DISCONTINUOUS` event.
    """
    so3 = SO3()
    model = EKFModel(
        manifold=so3,
        f=f_dynamics,
        h=h_measure,
        F_jac=F_jac,
        H_jac=H_jac,
        Q_fn=Q_fn,
        R=R_NOISE,
        obs_dim=6,
    )
    ekf = ManifoldEKF(model)
    prior = ManifoldGaussian(
        mean_point=SO3.identity(),
        cov=(initial_uncertainty_rad ** 2) * np.eye(3),
        manifold=so3,
    )
    cadence = CadenceMonitor(max_gap=max_gap_s, sensor_ids=["head_imu"])
    discont = DiscontinuityDetector(
        max_rate=max_rate_rad_per_s,
        distance=so3_geodesic,
        sensor_ids=["head_imu_orientation"],
    )
    return CodynamicSimulator(
        estimator=ekf, prior=prior, detectors=[cadence, discont]
    )


# --- Main run loop -------------------------------------------------------


def run(
    read_imu: Callable[[], tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    send_to_ur5e: Callable[[np.ndarray], None],
    *,
    duration_s: float,
    yaw_spring_k: float = 0.2,
) -> CodynamicSimulator:
    r"""Drive the simulator from a 9-axis IMU.

    ``read_imu()`` must return a tuple ``(t, omega_body, accel_body,
    mag_body)`` --- gyroscope (rad/s), accelerometer (m/s^2),
    magnetometer (any units, will be normalized internally if needed
    --- here it is assumed already normalized).

    Returns the simulator at the end of the run, so callers can
    inspect ``surprisal_log`` and ``state_at(t)``.
    """
    sim = build_simulator()
    t_start: float | None = None

    while True:
        t, omega_b, accel_b, mag_b = read_imu()
        if t_start is None:
            t_start = t
        if t - t_start > duration_s:
            return sim

        ft = FloatTime(float(t))
        # Gyro drives prediction --- record as control.
        sim.record_control(ft, np.asarray(omega_b, dtype=float))
        # Accel + mag drive update --- ingest as observation.
        y = np.concatenate(
            [np.asarray(accel_b, dtype=float),
             np.asarray(mag_b, dtype=float)]
        )
        sim.ingest(ft, y, sensor_id="head_imu")

        # Smoother-aware estimate at the current time.
        belief = sim.state_at(ft)
        R_hat = belief.mean_point

        # Wave the wand at the discontinuity detector with the SO(3) state.
        for det in sim.detectors:
            if det.__class__.__name__ == "DiscontinuityDetector":
                event = det.observe(ft, R_hat, "head_imu_orientation")
                if event is not None:
                    sim.report_surprisal(event)

        # Bail out on suspect IMU --- a real system might hold pose.
        if sim.surprisal_log.is_suspect("head_imu"):
            print(
                f"[head_imu] surprisal at t={float(ft.mu):.3f}; "
                f"holding pose"
            )
            continue

        R_target = control_law_springback_yaw(R_hat, yaw_spring_k=yaw_spring_k)
        send_to_ur5e(R_target)


# --- Stubs for hardware --------------------------------------------------


def _demo_read_imu() -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    r"""Stub for read_imu: simulates a head doing slow yaw + faster
    nodding, sampled at the call rate of the consumer."""
    t = time.monotonic()
    # True orientation: yaw rate 0.4 rad/s about z, pitch 0.3 rad amplitude.
    yaw = 0.4 * t
    pitch = 0.3 * np.sin(2.0 * t)
    R_true = SO3.exp_e(np.array([0.0, 0.0, yaw])) @ SO3.exp_e(
        np.array([0.0, pitch, 0.0])
    )
    omega_b = np.array([0.0, 0.6 * np.cos(2.0 * t), 0.4]) + 0.005 * np.random.randn(3)
    accel_b = R_true.T @ G_WORLD + 0.05 * np.random.randn(3)
    mag_b = R_true.T @ M_WORLD + 0.02 * np.random.randn(3)
    return t, omega_b, accel_b, mag_b


def _demo_send_to_ur5e(R_target: np.ndarray) -> None:
    r"""Stub for send_to_ur5e --- in production, route to RTDE / URScript."""
    xi = SO3.log_e(R_target)
    print(f"[ur5e] target axis-angle = {xi}")


if __name__ == "__main__":
    sim = run(_demo_read_imu, _demo_send_to_ur5e, duration_s=2.0)
    print(f"surprisal events: {len(sim.surprisal_log.all_suspect())}")
