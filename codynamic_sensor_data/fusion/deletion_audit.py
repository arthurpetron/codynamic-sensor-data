"""Finite matched-deletion audits of observation arrivals through a simulator."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from operator import index
from typing import Generic, TypeVar

from ..core.history import Stamped
from ..core.simulator import CodynamicSimulator
from ..core.time import TimeProto

Tm = TypeVar("Tm", bound=TimeProto)
S = TypeVar("S")
X = TypeVar("X")
A = TypeVar("A")
R = TypeVar("R")


@dataclass(frozen=True)
class SensorObservation(Stamped[Tm, S]):
    """A stamped payload and its ingest source. Occurrence IDs are supplied separately."""

    sensor_id: str = "default"


@dataclass(frozen=True)
class DeletionWitness(Generic[R]):
    """The same retained occurrences yielded these two distinguishable readouts."""

    retained: frozenset[str]
    first: R
    second: R


@dataclass(frozen=True)
class ObservationOrderAudit(Generic[R]):
    """Admissible masks actually compared, and the first disagreement if any."""

    masks_checked: int
    witness: DeletionWitness[R] | None


def audit_observation_orders(
    observations: Mapping[str, SensorObservation[Tm, S]],
    first_order: Sequence[str],
    second_order: Sequence[str],
    *,
    make_simulator: Callable[[], CodynamicSimulator[Tm, S, X, A]],
    readout: Callable[[CodynamicSimulator[Tm, S, X, A]], R],
    agree: Callable[[R, R], bool],
    admissible: Callable[[frozenset[str]], bool] | None = None,
    max_masks: int = 256,
) -> ObservationOrderAudit[R]:
    """Compare terminal readouts after matching deletions by occurrence ID.

    Each order must contain every mapping key exactly once. The orders specify
    *arrival* order; each payload keeps its original timestamp and sensor ID.
    For every retained set allowed by `admissible` (all by default), feed the
    matching observations to fresh simulators through their ordinary ingest
    path. The factory must reproduce the same prior, fixed observations, and
    applied controls, with independent mutable state and offline callbacks.
    The audited occurrences are additional to that fixed history. Payloads and
    readouts must be treated as immutable and replay must be deterministic.

    The first witness has the smallest number of deletions among admissible
    disagreements. An empty witness field certifies agreement on every admitted
    mask for this boundary and readout. With a tolerance comparator this is a
    pairwise measurement at that tolerance. Restrict admissible masks to encode
    required prerequisites. A family with no admissible masks raises ValueError.

    For n occurrences, up to 2**n masks and two replays per admitted mask.
    max_masks bounds the size of the *candidate* family before any replay;
    it never silently changes the intervention family or returns a partial pass.
    """
    events = dict(observations)
    first, second = tuple(first_order), tuple(second_order)
    labels = frozenset(events)
    for order in (first, second):
        if len(order) != len(labels) or frozenset(order) != labels:
            raise ValueError("Each order must list every observation ID exactly once")
    if (1 << len(labels)) > index(max_masks):
        raise ValueError("Candidate deletion masks exceed max_masks")

    def replay(
        sim: CodynamicSimulator[Tm, S, X, A],
        order: tuple[str, ...],
        retained: frozenset[str],
    ) -> R:
        for label in order:
            if label in retained:
                event = events[label]
                sim.ingest(event.t, event.value, sensor_id=event.sensor_id)
        return readout(sim)

    checked = 0
    for count in range(len(first) + 1):
        for deleted in combinations(first, count):
            retained = labels.difference(deleted)
            if admissible is not None and not admissible(retained):
                continue
            left, right = make_simulator(), make_simulator()
            if left is right:
                raise ValueError("make_simulator must return a fresh simulator for each replay")
            first_readout = replay(left, first, retained)
            second_readout = replay(right, second, retained)
            checked += 1
            if not agree(first_readout, second_readout):
                witness = DeletionWitness(retained, first_readout, second_readout)
                return ObservationOrderAudit(checked, witness)
    if not checked:
        raise ValueError("No admissible deletion masks")
    return ObservationOrderAudit(checked, None)
