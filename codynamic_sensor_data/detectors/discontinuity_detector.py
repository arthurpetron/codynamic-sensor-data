"""
codynamic_sensor_data.detectors.discontinuity_detector
=======================================================

Discontinuity detector: emits ``DISCONTINUOUS`` surprisal when a
sample's rate of change relative to the previous sample exceeds a
configured plausibility bound.

The "rate of change" is computed as a user-supplied distance function
:math:`d(\\cdot, \\cdot)` divided by elapsed time. The default
distance is the Euclidean norm of the difference for numpy-array
values --- override it to use geodesic distance on a manifold or a
domain-specific metric.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from ..core.surprisal import Surprisal, SurprisalCause

__all__ = ["DiscontinuityDetector"]


def _to_float(t) -> float:
    if hasattr(t, "mu"):
        return float(t.mu)
    return float(t)


def _default_distance(a: Any, b: Any) -> float:
    """L2 norm of the difference, assuming numpy-like values."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    return float(np.linalg.norm(a_arr - b_arr))


class DiscontinuityDetector:
    """
    Watches successive samples per sensor; trips when the implied rate
    of change exceeds the plausibility bound.

    Parameters
    ----------
    max_rate
        Plausibility bound on :math:`d(y_k, y_{k-1}) / \\Delta t`. A
        sample is flagged when its arrival rate exceeds this.
    distance
        Pluggable distance function. Defaults to L2.
        For SO(3) state, pass ``lambda a, b: np.linalg.norm(SO3.log_e(a.T @ b))``.
    sensor_ids
        Optional whitelist; ``None`` means all sensors.
    epsilon_dt
        Lower bound on :math:`\\Delta t` to avoid division-by-zero
        spikes when two samples land at the same timestamp. Default
        ``1e-9``.
    """

    def __init__(
        self,
        max_rate: float,
        *,
        distance: Callable[[Any, Any], float] = _default_distance,
        sensor_ids: Optional[list[str]] = None,
        epsilon_dt: float = 1e-9,
    ) -> None:
        if max_rate <= 0.0:
            raise ValueError(f"max_rate must be positive, got {max_rate}")
        if epsilon_dt <= 0.0:
            raise ValueError(f"epsilon_dt must be positive, got {epsilon_dt}")
        self.max_rate = float(max_rate)
        self.distance = distance
        self._sensor_filter = set(sensor_ids) if sensor_ids is not None else None
        self.epsilon_dt = float(epsilon_dt)
        self._last_t: dict[str, Any] = {}
        self._last_v: dict[str, Any] = {}

    def observe(
        self, t, value: Any, sensor_id: str
    ) -> Optional[Surprisal]:
        if self._sensor_filter is not None and sensor_id not in self._sensor_filter:
            return None
        last_t = self._last_t.get(sensor_id)
        last_v = self._last_v.get(sensor_id)
        self._last_t[sensor_id] = t
        self._last_v[sensor_id] = value
        if last_t is None:
            return None
        dt = max(_to_float(t) - _to_float(last_t), self.epsilon_dt)
        d = self.distance(last_v, value)
        rate = d / dt
        if rate > self.max_rate:
            return Surprisal(
                sensor_id=sensor_id,
                t=t,
                cause=SurprisalCause.DISCONTINUOUS,
                evidence={
                    "distance": d,
                    "dt": dt,
                    "rate": rate,
                    "max_rate": self.max_rate,
                },
            )
        return None

    def reset(self, sensor_id: str | None = None) -> None:
        if sensor_id is None:
            self._last_t.clear()
            self._last_v.clear()
        else:
            self._last_t.pop(sensor_id, None)
            self._last_v.pop(sensor_id, None)
