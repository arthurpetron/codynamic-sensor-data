"""
codynamic_sensor_data.core.history
===================================

Stamped data and time-ordered history.

The :class:`DataProvider` protocol abstracts away how sensor data
arrives: in-memory queue, file replay, network stream, another
simulator. Anything implementing it can be plugged into the simulator.

The :class:`History` is the default in-memory implementation. It keeps
samples in time order and supports

- ``insert(sample)`` --- log a new stamped value;
- ``history(t_lo, t_hi)`` --- range query (inclusive on both ends);
- ``latest()`` --- most recent stamped sample, or ``None``;
- ``truncate_before(t)`` --- drop samples strictly before ``t``, used
  for the committed-horizon trim downstream of an actuator.

Larger workloads should swap in a backed store (sqlite, time-series
DB) implementing the same protocol.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass
from typing import Generic, Iterable, Protocol, TypeVar, runtime_checkable

__all__ = [
    "Stamped",
    "DataProvider",
    "History",
]

Tm = TypeVar("Tm")
S = TypeVar("S")


@dataclass(frozen=True)
class Stamped(Generic[Tm, S]):
    """A value at a known time. ``Tm`` and ``S`` are whatever the
    pipeline is parameterized over."""

    t: Tm
    value: S


@runtime_checkable
class DataProvider(Protocol, Generic[Tm, S]):
    """
    Source of timestamped data.

    A live sensor, a replay of a logged file, a network stream, or
    another simulator can all implement this. The simulator only ever
    talks to data through this protocol.
    """

    def history(self, t_lo: Tm, t_hi: Tm) -> Iterable[Stamped[Tm, S]]:
        """All samples ``s`` with ``t_lo <= s.t <= t_hi``, in time order."""
        ...

    def latest(self) -> Stamped[Tm, S] | None:
        """Most recent sample, or ``None`` if empty."""
        ...


class History(Generic[Tm, S]):
    """
    In-memory, time-ordered, rewindable history.

    Implementation note: insertion is O(log n) for the position lookup
    plus O(n) for the list shift. For high-rate logging this is
    adequate up to a few million samples; beyond that, a sorted-tree
    backed store (e.g. ``sortedcontainers.SortedList``) is the
    appropriate swap-in.

    The class is generic over time and value types. ``Tm`` only needs
    to support ``<``; the standard library's ``bisect`` does the rest.
    """

    def __init__(self) -> None:
        self._items: list[Stamped[Tm, S]] = []
        self._keys: list[Tm] = []

    def __len__(self) -> int:
        return len(self._items)

    def insert(self, sample: Stamped[Tm, S]) -> None:
        idx = bisect_left(self._keys, sample.t)
        self._keys.insert(idx, sample.t)
        self._items.insert(idx, sample)

    def history(self, t_lo: Tm, t_hi: Tm) -> Iterable[Stamped[Tm, S]]:
        lo = bisect_left(self._keys, t_lo)
        hi = bisect_right(self._keys, t_hi)
        return list(self._items[lo:hi])

    def latest(self) -> Stamped[Tm, S] | None:
        return self._items[-1] if self._items else None

    def earliest(self) -> Stamped[Tm, S] | None:
        return self._items[0] if self._items else None

    def truncate_before(self, t: Tm) -> int:
        """
        Drop samples strictly before ``t``. Returns the count removed.

        Used to trim history beyond the actuator's committed horizon ---
        once a control input has physically committed, samples earlier
        than the latest commit cannot affect future actuation and may
        be discarded.
        """
        idx = bisect_left(self._keys, t)
        del self._items[:idx]
        del self._keys[:idx]
        return idx
