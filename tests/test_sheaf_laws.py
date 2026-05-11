"""Test the sheaf protocol laws on IntervalSheaf."""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import (
    GluingFailure,
    Interval,
    IntervalSheaf,
    SampledSection,
)


def _section(ts: list[float], ys: list[float]) -> SampledSection:
    return SampledSection(ts=np.asarray(ts), ys=np.asarray(ys))


def test_intersection_basic() -> None:
    a = Interval(0.0, 1.0)
    b = Interval(0.5, 1.5)
    ov = a.intersect(b)
    assert ov.lo == 0.5 and ov.hi == 1.0
    assert not ov.is_empty()


def test_intersection_empty() -> None:
    a = Interval(0.0, 1.0)
    b = Interval(2.0, 3.0)
    ov = a.intersect(b)
    assert ov.is_empty()


def test_restriction_is_functorial() -> None:
    """rho^V_W . rho^U_V == rho^U_W for W ⊆ V ⊆ U."""
    sh = IntervalSheaf()
    s = _section([0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 1.0, 2.0, 3.0, 4.0])
    U = Interval(0.0, 1.0)
    V = Interval(0.2, 0.9)
    W = Interval(0.4, 0.7)
    direct = sh.restrict(s, W)
    indirect = sh.restrict(sh.restrict(s, V), W)
    assert np.array_equal(direct.ts, indirect.ts)
    assert np.array_equal(direct.ys, indirect.ys)


def test_agreement_is_reflexive() -> None:
    sh = IntervalSheaf()
    s = _section([0.0, 0.5, 1.0], [1.0, 2.0, 3.0])
    assert sh.agree(s, s, Interval(0.0, 1.0))


def test_agreement_is_symmetric() -> None:
    sh = IntervalSheaf(tol=1e-6)
    s1 = _section([0.0, 0.5, 1.0], [1.0, 2.0, 3.0])
    s2 = _section([0.0, 0.5, 1.0], [1.0, 2.0, 3.0])
    ov = Interval(0.0, 1.0)
    assert sh.agree(s1, s2, ov) == sh.agree(s2, s1, ov)


def test_glue_succeeds_when_sections_agree() -> None:
    sh = IntervalSheaf(tol=1e-6)
    s1 = _section([0.0, 0.5, 1.0], [1.0, 2.0, 3.0])
    s2 = _section([0.5, 1.0, 1.5], [2.0, 3.0, 4.0])  # agrees on [0.5, 1.0]
    glued = sh.glue({Interval(0.0, 1.0): s1, Interval(0.5, 1.5): s2})
    # Glued section should cover [0, 1.5] with averaged values where
    # timestamps coincide.
    assert glued.ts[0] == 0.0
    assert glued.ts[-1] == 1.5
    assert np.isclose(glued.ys[np.where(glued.ts == 0.5)[0][0]], 2.0)


def test_glue_fails_when_sections_disagree() -> None:
    sh = IntervalSheaf(tol=1e-6)
    s1 = _section([0.0, 0.5, 1.0], [1.0, 2.0, 3.0])
    # Disagrees at t=0.5: 99.0 vs 2.0
    s2 = _section([0.5, 1.0, 1.5], [99.0, 3.0, 4.0])
    with pytest.raises(GluingFailure) as excinfo:
        sh.glue({Interval(0.0, 1.0): s1, Interval(0.5, 1.5): s2})
    err = excinfo.value
    assert err.region_a == Interval(0.0, 1.0)
    assert err.region_b == Interval(0.5, 1.5)
    assert not err.overlap.is_empty()
