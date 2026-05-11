"""
codynamic_sensor_data.core.realtime
===================================

Realtime lead/lag indicators.

A codynamic system can query or predict state at a time different from
wall-clock "now." This module gives that offset a small value type so
applications can display it directly:

* negative: the represented state is behind realtime;
* near zero: realtime;
* positive: the represented state is ahead of realtime.

The value is intentionally presentation-friendly but UI-agnostic. A
terminal can show ``-0.051s``; a dashboard can map ``dial_value`` onto
an analog dial centered at realtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "RealtimeRelation",
    "RealtimeLag",
    "realtime_lag",
]


class RealtimeRelation(Enum):
    """Relationship between represented state time and wall-clock time."""

    LAGGING = "lagging"
    REALTIME = "realtime"
    LEADING = "leading"


@dataclass(frozen=True)
class RealtimeLag:
    """
    Signed realtime offset in seconds.

    ``seconds = represented_time - wall_time``. Negative values mean
    the system is behind wall-clock realtime; positive values mean it
    is predicting ahead.
    """

    seconds: float
    epsilon: float = 0.005

    @property
    def relation(self) -> RealtimeRelation:
        if abs(self.seconds) <= self.epsilon:
            return RealtimeRelation.REALTIME
        if self.seconds < 0.0:
            return RealtimeRelation.LAGGING
        return RealtimeRelation.LEADING

    @property
    def label(self) -> str:
        if self.relation is RealtimeRelation.REALTIME:
            return "realtime"
        return f"{self.seconds:+.3f}s"

    def dial_value(self, span: float = 0.1) -> float:
        """
        Normalize to ``[-1, 1]`` for an analog dial.

        ``span`` is the offset in seconds that maps to the dial edge.
        Values beyond the span saturate.
        """
        if span <= 0.0:
            raise ValueError(f"span must be positive, got {span}")
        return max(-1.0, min(1.0, self.seconds / span))


def realtime_lag(
    represented_t: Any,
    wall_t: Any,
    *,
    epsilon: float = 0.005,
) -> RealtimeLag:
    """Compute ``represented_t - wall_t`` as a :class:`RealtimeLag`."""
    return RealtimeLag(
        seconds=_to_float(represented_t) - _to_float(wall_t),
        epsilon=epsilon,
    )


def _to_float(t: Any) -> float:
    if hasattr(t, "mu"):
        return float(t.mu)
    return float(t)
