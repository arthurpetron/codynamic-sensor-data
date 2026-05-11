"""Test the rewindable history."""

from __future__ import annotations

from codynamic_sensor_data import FloatTime, History, Stamped


def test_insert_in_order() -> None:
    h: History[FloatTime, float] = History()
    for t in (1.0, 2.0, 3.0):
        h.insert(Stamped(t=FloatTime(t), value=t * 10.0))
    assert len(h) == 3
    assert h.latest().value == 30.0
    assert h.earliest().value == 10.0


def test_insert_out_of_order() -> None:
    """Out-of-order inserts must yield the same in-memory order as
    in-order inserts."""
    h_inorder: History[FloatTime, float] = History()
    h_outoforder: History[FloatTime, float] = History()
    for t in (1.0, 2.0, 3.0):
        h_inorder.insert(Stamped(t=FloatTime(t), value=t))
    for t in (2.0, 1.0, 3.0):
        h_outoforder.insert(Stamped(t=FloatTime(t), value=t))
    a = list(h_inorder.history(FloatTime(0.0), FloatTime(10.0)))
    b = list(h_outoforder.history(FloatTime(0.0), FloatTime(10.0)))
    assert [s.t for s in a] == [s.t for s in b]
    assert [s.value for s in a] == [s.value for s in b]


def test_range_query_inclusive() -> None:
    h: History[FloatTime, float] = History()
    for t in (0.0, 1.0, 2.0, 3.0, 4.0):
        h.insert(Stamped(t=FloatTime(t), value=t))
    out = list(h.history(FloatTime(1.0), FloatTime(3.0)))
    assert [s.value for s in out] == [1.0, 2.0, 3.0]


def test_truncate_before() -> None:
    h: History[FloatTime, float] = History()
    for t in (0.0, 1.0, 2.0, 3.0, 4.0):
        h.insert(Stamped(t=FloatTime(t), value=t))
    removed = h.truncate_before(FloatTime(2.0))
    assert removed == 2  # 0.0 and 1.0 are gone
    assert h.earliest().value == 2.0


def test_empty_latest() -> None:
    h: History[FloatTime, float] = History()
    assert h.latest() is None
    assert h.earliest() is None
