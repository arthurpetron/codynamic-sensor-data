"""
Head-IMU-to-arm sketch
=======================

A skeletal version of the head-IMU-to-UR5e teleoperation system
written against the generic library. The actual IMU read and UR5e
commit are stubs (the hardware bindings live in your existing
codynamic_head_imu_to_UR5e_sim repo); the point here is to show the
shape of the data flow when expressed via the protocols.

State :math:`x \\in \\mathbb{R}^3` is roll / pitch / yaw of the head,
treated as locally Euclidean (the proper SO(3) version requires the
manifold layer; see ``Manifold`` in ``core.manifold``).
Observation :math:`y \\in \\mathbb{R}^3` is the IMU's reported
orientation. Control :math:`u \\in \\mathbb{R}^3` is the UR5e TCP
orientation command.

Algorithmic sketch::

    while True:
        t, y = read_imu()
        pipe.ingest(t, y)
        x_hat = pipe.state_at(t).mean()
        u = control_law(x_hat)            # spring-back yaw, etc.
        send_to_ur5e(u)
        pipe.actuate(t, u)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from codynamic_sensor_data import quickstart_pipeline


def control_law_springback_yaw(
    x_hat: np.ndarray,
    yaw_spring_k: float = 0.2,
) -> np.ndarray:
    """
    Spring-back yaw, pass-through roll/pitch.

    The TCP follows the head's roll and pitch directly but the yaw is
    pulled toward zero with gain ``yaw_spring_k``. Same shape as your
    existing system's spring-back behavior --- swap with your real
    control law.
    """
    u = x_hat.copy()
    u[2] = (1.0 - yaw_spring_k) * x_hat[2]
    return u


def run(
    read_imu: Callable[[], tuple[float, np.ndarray]],
    send_to_ur5e: Callable[[np.ndarray], None],
    *,
    duration_s: float,
) -> None:
    pipe = quickstart_pipeline(
        state_dim=3,
        obs_dim=3,
        process_noise=1e-3,
        measurement_noise=1e-2,
        initial_uncertainty=1.0,
    )
    t_start: float | None = None
    while True:
        t, y = read_imu()
        if t_start is None:
            t_start = t
        if t - t_start > duration_s:
            return
        pipe.ingest(t, y)
        x_hat = pipe.state_at(t).mean()
        u = control_law_springback_yaw(x_hat)
        send_to_ur5e(u)
        pipe.actuate(t, u)


def _demo_read_imu() -> tuple[float, np.ndarray]:
    """Stub: in real use, read the IMU. Here, a sinusoidal signal."""
    import time

    t = time.monotonic()
    rpy = np.array(
        [0.3 * np.sin(t), 0.2 * np.sin(0.7 * t), 0.5 * np.sin(0.3 * t)]
    )
    return t, rpy + 0.02 * np.random.randn(3)


def _demo_send_to_ur5e(u: np.ndarray) -> None:
    """Stub: in real use, send to the UR5e via RTDE/URScript."""
    print(f"[ur5e] u = {u}")


if __name__ == "__main__":
    run(_demo_read_imu, _demo_send_to_ur5e, duration_s=2.0)
