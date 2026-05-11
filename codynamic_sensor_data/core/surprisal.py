"""
codynamic_sensor_data.core.surprisal
=====================================

Data surprisal --- when ground-truth sensor assumption is forfeit.

In the codynamic framing, sensors are ground truth by default. Their
data is taken at face value and the simulator reconstructs state to be
consistent with it. There are precisely three regimes in which a
sensor forfeits this status:

1. **Unresponsive** --- the sensor stops producing data within its
   expected cadence.
2. **Misaligned** --- the sensor's data is internally consistent but
   disagrees on overlap with another ground-truth sensor (i.e. the
   sheaf gluing axiom fails).
3. **Discontinuous** --- the data exhibits non-physical jumps relative
   to its own past (state derivative exceeds a plausibility bound, or
   the sample violates an invariant of the sensor's manifold).

Each regime trips a :class:`Surprisal` event with a structured cause.
**Detection is decoupled from policy.** What to do with a suspect
sensor (clamp, reweight, fork, alarm, fall back to alternates) is a
downstream decision; this module only records the event.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar

__all__ = [
    "SurprisalCause",
    "Surprisal",
    "SurprisalLog",
]

Tm = TypeVar("Tm")
S = TypeVar("S")


class SurprisalCause(Enum):
    """
    Three regimes in which a sensor's ground-truth status is forfeit.
    See module docstring for the precise definitions.
    """

    UNRESPONSIVE = "unresponsive"
    MISALIGNED = "misaligned"
    DISCONTINUOUS = "discontinuous"


@dataclass(frozen=True)
class Surprisal(Generic[Tm, S]):
    """
    A single surprisal event.

    Attributes
    ----------
    sensor_id
        Identifier of the sensor whose ground-truth status is being
        questioned.
    t
        Time of the event, in whatever ``Tm`` the simulator uses.
    cause
        Which regime tripped (see :class:`SurprisalCause`).
    evidence
        Cause-specific structured data:

        - ``UNRESPONSIVE``: the elapsed gap since the last sample, or
          the expected cadence / observed cadence ratio.
        - ``MISALIGNED``: the :class:`GluingFailure` payload --- the
          two disagreeing sections and the overlap region they
          disagreed on.
        - ``DISCONTINUOUS``: the offending sample, the previous sample,
          and the discontinuity magnitude (e.g. derivative norm).
    """

    sensor_id: str
    t: Tm
    cause: SurprisalCause
    evidence: Any


class SurprisalLog(Generic[Tm, S]):
    """
    In-memory log of surprisal events, keyed by sensor id.

    Lightweight by design --- if you need persistent surprisal
    auditing, swap in a backed implementation that satisfies the same
    interface.
    """

    def __init__(self) -> None:
        self._events: dict[str, list[Surprisal[Tm, S]]] = {}

    def record(self, event: Surprisal[Tm, S]) -> None:
        self._events.setdefault(event.sensor_id, []).append(event)

    def for_sensor(self, sensor_id: str) -> list[Surprisal[Tm, S]]:
        return list(self._events.get(sensor_id, []))

    def is_suspect(self, sensor_id: str) -> bool:
        """A sensor is suspect if it has any outstanding surprisal events.

        Suspicion is *latching* by default: once tripped, the sensor
        remains suspect until :meth:`clear` is called. Downstream policy
        decides when to clear (e.g. after a calibration step or after
        a contiguous window of agreement)."""
        return bool(self._events.get(sensor_id))

    def clear(self, sensor_id: str) -> None:
        """Drop all surprisal events for a sensor (it is no longer
        suspect)."""
        self._events.pop(sensor_id, None)

    def all_suspect(self) -> list[str]:
        """List of sensor ids currently marked suspect."""
        return [sid for sid, events in self._events.items() if events]
