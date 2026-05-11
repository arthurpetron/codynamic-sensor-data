"""
codynamic_sensor_data.detectors.cadence_monitor
================================================

Cadence monitor: emits ``UNRESPONSIVE`` surprisal when a sensor goes
silent longer than its configured maximum gap.
"""

from __future__ import annotations

from typing import Any, Optional

from ..core.surprisal import Surprisal, SurprisalCause

__all__ = ["CadenceMonitor"]


# Relative slack on ``max_gap`` to absorb floating-point timestamp jitter.
# Without this, a sample arriving at the *nominal* configured cadence
# (e.g. 20 Hz, dt=0.05 s) will trip the monitor whenever timestamp
# arithmetic yields a residual like 0.05 + 1e-17. The slack is small
# enough that it never lets a genuinely late sample through.
_GAP_RTOL = 1e-9


def _to_float(t) -> float:
    if hasattr(t, "mu"):
        return float(t.mu)
    return float(t)


class CadenceMonitor:
    """
    Watches the inter-arrival time of samples per sensor.

    Parameters
    ----------
    max_gap
        Maximum allowed elapsed time between consecutive samples for
        a sensor, in the same units as the simulator's ``Tm``. If the
        gap exceeds this, an ``UNRESPONSIVE`` event is emitted *on the
        next sample after the silence*.
    sensor_ids
        Optional whitelist of sensor ids this monitor tracks. ``None``
        (the default) means "every sensor that ingests".

    Notes
    -----
    The monitor cannot detect "the sensor has been silent for the past
    second" purely from observation events --- without a tick from
    somewhere, it does not know the wall-clock advanced. Consequently
    it raises only retrospectively, when a delayed sample finally
    arrives. For *prospective* detection, the simulator (or an
    external scheduler) must call :meth:`tick` periodically with the
    current wall-clock time.

    A small relative tolerance ``_GAP_RTOL`` is applied to ``max_gap``
    in the trip comparison so that samples arriving at the *nominal*
    cadence are not erroneously flagged due to floating-point
    timestamp arithmetic. The tolerance is :math:`10^{-9}` relative,
    which is invisible to any real sensor schedule.
    """

    def __init__(
        self,
        max_gap: float,
        *,
        sensor_ids: Optional[list[str]] = None,
    ) -> None:
        if max_gap <= 0.0:
            raise ValueError(f"max_gap must be positive, got {max_gap}")
        self.max_gap = float(max_gap)
        self._sensor_filter = set(sensor_ids) if sensor_ids is not None else None
        self._last_t: dict[str, Any] = {}

    def observe(
        self, t, value: Any, sensor_id: str
    ) -> Optional[Surprisal]:
        if self._sensor_filter is not None and sensor_id not in self._sensor_filter:
            return None
        last = self._last_t.get(sensor_id)
        self._last_t[sensor_id] = t
        if last is None:
            return None
        gap = _to_float(t) - _to_float(last)
        if gap > self.max_gap * (1.0 + _GAP_RTOL):
            return Surprisal(
                sensor_id=sensor_id,
                t=t,
                cause=SurprisalCause.UNRESPONSIVE,
                evidence={"gap": gap, "max_gap": self.max_gap},
            )
        return None

    def tick(self, t_now, sensor_id: str) -> Optional[Surprisal]:
        """
        Prospective check: at wall-clock time ``t_now``, how long has
        ``sensor_id`` been silent?

        Returns a :class:`Surprisal` if the silence exceeds
        ``max_gap``. Does not modify the last-seen state --- safe to
        call repeatedly without producing duplicate-on-arrival events.
        """
        last = self._last_t.get(sensor_id)
        if last is None:
            return None
        gap = _to_float(t_now) - _to_float(last)
        if gap > self.max_gap * (1.0 + _GAP_RTOL):
            return Surprisal(
                sensor_id=sensor_id,
                t=t_now,
                cause=SurprisalCause.UNRESPONSIVE,
                evidence={"gap": gap, "max_gap": self.max_gap, "prospective": True},
            )
        return None

    def reset(self, sensor_id: str | None = None) -> None:
        if sensor_id is None:
            self._last_t.clear()
        else:
            self._last_t.pop(sensor_id, None)
