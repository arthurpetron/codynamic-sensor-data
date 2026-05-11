"""
Test the UncertainTime type slot.

Architectural commitment under test: time can carry its own
uncertainty --- the duronic "extended now" --- and the protocol does
not assume Tm is a real number.
"""

from __future__ import annotations

import math

import pytest

from codynamic_sensor_data import UncertainTime


def test_sigma_must_be_nonnegative() -> None:
    UncertainTime(mu=1.0, sigma=0.0)
    UncertainTime(mu=1.0, sigma=0.5)
    with pytest.raises(ValueError):
        UncertainTime(mu=1.0, sigma=-0.1)


def test_addition_combines_variances() -> None:
    a = UncertainTime(mu=1.0, sigma=0.3)
    b = UncertainTime(mu=2.0, sigma=0.4)
    c = a + b
    assert c.mu == pytest.approx(3.0)
    assert c.sigma == pytest.approx(math.hypot(0.3, 0.4))  # 0.5


def test_subtraction_combines_variances() -> None:
    """Independence assumption: variance adds even on subtraction."""
    a = UncertainTime(mu=2.0, sigma=0.3)
    b = UncertainTime(mu=1.0, sigma=0.4)
    c = a - b
    assert c.mu == pytest.approx(1.0)
    assert c.sigma == pytest.approx(math.hypot(0.3, 0.4))


def test_strict_ordering_is_conservative() -> None:
    """a < b iff (a.mu + a.sigma) < (b.mu - b.sigma) --- one-sigma supports
    must be strictly disjoint."""
    a = UncertainTime(mu=0.0, sigma=0.1)
    b = UncertainTime(mu=1.0, sigma=0.1)
    assert a < b

    # Overlapping supports: not strictly less, even though means differ.
    c = UncertainTime(mu=0.0, sigma=0.6)
    d = UncertainTime(mu=1.0, sigma=0.6)
    assert not (c < d)


def test_le_falls_back_to_means() -> None:
    """__le__ uses the mean to break ties between overlapping supports."""
    a = UncertainTime(mu=0.0, sigma=1.0)
    b = UncertainTime(mu=1.0, sigma=1.0)
    assert a <= b
    assert not (b <= a)


def test_overlaps_disjoint() -> None:
    a = UncertainTime(mu=0.0, sigma=0.1)
    b = UncertainTime(mu=1.0, sigma=0.1)
    assert not a.overlaps(b)
    assert not b.overlaps(a)


def test_overlaps_coincident() -> None:
    a = UncertainTime(mu=0.0, sigma=0.5)
    b = UncertainTime(mu=0.5, sigma=0.5)
    assert a.overlaps(b)
    assert b.overlaps(a)


def test_overlaps_k_sigma_widens() -> None:
    """k-sigma support widens the test --- 2-sigma supports overlap where
    1-sigma supports do not."""
    a = UncertainTime(mu=0.0, sigma=0.4)
    b = UncertainTime(mu=1.0, sigma=0.4)
    assert not a.overlaps(b, k=1.0)
    assert a.overlaps(b, k=2.0)


def test_from_access_time_biases_observation_before_access_time() -> None:
    t = UncertainTime.from_access_time(10.0, sigma=0.1)
    assert t.mu == pytest.approx(9.9)
    assert t.sigma == pytest.approx(0.1)
    assert t.mu < 10.0


def test_from_access_time_cover_respects_temporal_bracket() -> None:
    t = UncertainTime.from_access_time(
        10.0,
        sigma=0.5,
        previous_t=9.9,
        next_t=10.5,
        cover_k=2.0,
    )
    lo, hi = t.support(k=2.0)
    assert lo >= 9.9 - 1e-12
    assert hi <= 10.0 + 1e-12
    assert t.mu < 10.0


def test_from_access_time_can_use_next_time_as_upper_bound() -> None:
    t = UncertainTime.from_access_time(
        10.0,
        sigma=0.1,
        previous_t=9.0,
        next_t=9.95,
        cover_k=1.0,
    )
    lo, hi = t.support(k=1.0)
    assert lo >= 9.0
    assert hi <= 9.95


def test_from_access_time_rejects_invalid_bracket() -> None:
    with pytest.raises(ValueError):
        UncertainTime.from_access_time(
            10.0,
            sigma=0.1,
            previous_t=10.1,
            next_t=10.2,
        )


def test_support_rejects_negative_k() -> None:
    with pytest.raises(ValueError):
        UncertainTime(mu=1.0, sigma=0.1).support(k=-1.0)
