"""Tests for the manifold-section sheaf."""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import (
    GluingFailure,
    Interval,
    ManifoldSectionSheaf,
    SO3,
    StampedManifoldSection,
)
from codynamic_sensor_data.fusion.manifold_section_sheaf import (
    first_representative,
    frechet_mean,
)


def _section(ts: list[float], rotations: list[np.ndarray]) -> StampedManifoldSection:
    return StampedManifoldSection(ts=np.asarray(ts), points=tuple(rotations))


def test_restriction_is_functorial_on_so3() -> None:
    so3 = SO3()
    sh = ManifoldSectionSheaf(manifold=so3, tol=1e-6)
    Rs = [SO3.exp_e(0.1 * np.array([t, 0.0, 0.0])) for t in [0.0, 0.25, 0.5, 0.75, 1.0]]
    s = _section([0.0, 0.25, 0.5, 0.75, 1.0], Rs)
    V = Interval(0.2, 0.9)
    W = Interval(0.4, 0.7)
    direct = sh.restrict(s, W)
    indirect = sh.restrict(sh.restrict(s, V), W)
    assert np.array_equal(direct.ts, indirect.ts)
    assert len(direct.points) == len(indirect.points)
    for p1, p2 in zip(direct.points, indirect.points):
        assert np.allclose(p1, p2)


def test_agreement_is_reflexive_on_so3() -> None:
    so3 = SO3()
    sh = ManifoldSectionSheaf(manifold=so3, tol=1e-6)
    Rs = [SO3.exp_e(np.array([0.0, 0.0, 0.3 * t])) for t in [0.0, 0.5, 1.0]]
    s = _section([0.0, 0.5, 1.0], Rs)
    assert sh.agree(s, s, Interval(0.0, 1.0))


def test_agreement_is_symmetric_on_so3() -> None:
    so3 = SO3()
    sh = ManifoldSectionSheaf(manifold=so3, tol=1e-6)
    Rs1 = [SO3.exp_e(np.array([0.0, 0.0, 0.3 * t])) for t in [0.0, 0.5, 1.0]]
    eps = 1e-9
    Rs2 = [SO3.exp_e(np.array([eps, 0.0, 0.3 * t])) for t in [0.0, 0.5, 1.0]]
    s1 = _section([0.0, 0.5, 1.0], Rs1)
    s2 = _section([0.0, 0.5, 1.0], Rs2)
    ov = Interval(0.0, 1.0)
    assert sh.agree(s1, s2, ov) == sh.agree(s2, s1, ov)


def test_section_validation_ts_must_be_nondecreasing() -> None:
    so3 = SO3()
    with pytest.raises(ValueError):
        StampedManifoldSection(
            ts=np.array([1.0, 0.0, 0.5]),
            points=(np.eye(3), np.eye(3), np.eye(3)),
        )


def test_section_validation_length_mismatch() -> None:
    with pytest.raises(ValueError):
        StampedManifoldSection(
            ts=np.array([0.0, 1.0]),
            points=(np.eye(3),),
        )


def test_agreement_fails_when_rotations_differ() -> None:
    so3 = SO3()
    sh = ManifoldSectionSheaf(manifold=so3, tol=1e-3)
    Rs1 = [SO3.exp_e(np.array([0.0, 0.0, 0.3 * t])) for t in [0.0, 0.5, 1.0]]
    Rs2 = [SO3.exp_e(np.array([0.0, 0.0, 0.3 * t + 0.1])) for t in [0.0, 0.5, 1.0]]
    s1 = _section([0.0, 0.5, 1.0], Rs1)
    s2 = _section([0.0, 0.5, 1.0], Rs2)
    assert not sh.agree(s1, s2, Interval(0.0, 1.0))


def test_glue_succeeds_with_frechet_mean_default() -> None:
    so3 = SO3()
    sh = ManifoldSectionSheaf(manifold=so3, tol=1e-3)
    Rs1 = [SO3.exp_e(np.array([0.0, 0.0, 0.3 * t])) for t in [0.0, 0.5, 1.0]]
    Rs2 = [SO3.exp_e(np.array([0.0, 0.0, 0.3 * t])) for t in [0.5, 1.0, 1.5]]
    s1 = _section([0.0, 0.5, 1.0], Rs1)
    s2 = _section([0.5, 1.0, 1.5], Rs2)
    glued = sh.glue({Interval(0.0, 1.0): s1, Interval(0.5, 1.5): s2})
    assert glued.ts[0] == 0.0
    assert glued.ts[-1] == 1.5
    overlap_idx = list(np.where(glued.ts == 0.5)[0])
    assert len(overlap_idx) == 1, "0.5 should be deduped"
    glued_R_at_05 = glued.points[overlap_idx[0]]
    expected = SO3.exp_e(np.array([0.0, 0.0, 0.15]))
    err = float(np.linalg.norm(SO3.log_e(glued_R_at_05.T @ expected)))
    assert err < 1e-6


def test_glue_fails_when_rotations_disagree_on_overlap() -> None:
    so3 = SO3()
    sh = ManifoldSectionSheaf(manifold=so3, tol=1e-3)
    Rs1 = [SO3.exp_e(np.array([0.0, 0.0, 0.3 * t])) for t in [0.0, 0.5, 1.0]]
    Rs2_disagree = [
        SO3.exp_e(np.array([0.0, 0.0, 0.3 * 0.5 + 0.5])),
        SO3.exp_e(np.array([0.0, 0.0, 0.3 * 1.0])),
        SO3.exp_e(np.array([0.0, 0.0, 0.3 * 1.5])),
    ]
    s1 = _section([0.0, 0.5, 1.0], Rs1)
    s2 = _section([0.5, 1.0, 1.5], Rs2_disagree)
    with pytest.raises(GluingFailure):
        sh.glue({Interval(0.0, 1.0): s1, Interval(0.5, 1.5): s2})


def test_first_representative_strategy() -> None:
    """Strategy: pick the first section's value rather than averaging.

    With first_representative as glue strategy and two near-equal SO(3)
    points at the same timestamp, the chosen point is bitwise one of
    the inputs --- never a Fréchet mean."""
    so3 = SO3()
    sh = ManifoldSectionSheaf(
        manifold=so3, tol=1e-3, glue_strategy=first_representative
    )
    R_a = SO3.exp_e(np.array([0.0, 0.0, 0.1]))
    R_b = SO3.exp_e(np.array([0.0, 0.0, 0.10001]))
    s_a = _section([0.5], [R_a])
    s_b = _section([0.5], [R_b])
    glued = sh.glue({Interval(0.0, 0.7): s_a, Interval(0.3, 1.0): s_b})
    chosen = glued.points[0]
    err_a = float(np.linalg.norm(SO3.log_e(chosen.T @ R_a)))
    err_b = float(np.linalg.norm(SO3.log_e(chosen.T @ R_b)))
    assert min(err_a, err_b) < 1e-9


def test_frechet_mean_of_singleton() -> None:
    so3 = SO3()
    R = SO3.exp_e(np.array([0.1, 0.2, 0.3]))
    out = frechet_mean([R], so3)
    assert np.allclose(out, R)


def test_frechet_mean_of_two_close_rotations() -> None:
    """The Fréchet mean of two close rotations is roughly halfway between."""
    so3 = SO3()
    R_a = SO3.exp_e(np.array([0.0, 0.0, 0.0]))
    R_b = SO3.exp_e(np.array([0.0, 0.0, 0.4]))
    mean = frechet_mean([R_a, R_b], so3)
    expected = SO3.exp_e(np.array([0.0, 0.0, 0.2]))
    err = float(np.linalg.norm(SO3.log_e(mean.T @ expected)))
    assert err < 1e-9
