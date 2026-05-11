"""Detector protocol."""

from __future__ import annotations

from typing import Any, Generic, Optional, Protocol, TypeVar, runtime_checkable

from ..core.surprisal import Surprisal
from ..core.time import TimeProto

__all__ = ["Detector"]

Tm = TypeVar("Tm", bound=TimeProto)
S = TypeVar("S")


@runtime_checkable
class Detector(Protocol, Generic[Tm, S]):
    """
    A detector watches every ingested sample and may emit a
    :class:`Surprisal <codynamic_sensor_data.core.surprisal.Surprisal>`
    event when something looks wrong.

    The simulator calls :meth:`observe` on each detector for each
    ``ingest``. Returning ``None`` means "nothing to report"; returning
    a :class:`Surprisal` instance enters that event into the simulator's
    surprisal log.

    Detectors are stateful by convention --- they hold whatever rolling
    state is needed (last timestamp, last value, baseline, ...). The
    simulator does not save/restore detector state on rewind; the
    detectors that ship here are designed so that this is acceptable
    (their state reduces to "what was the last sample I saw?", which
    causal data flow already implies).
    """

    def observe(
        self, t: Tm, value: S, sensor_id: str
    ) -> Optional[Surprisal]: ...
