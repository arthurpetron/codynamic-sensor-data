"""
codynamic_sensor_data.fusion.manifold_section_sheaf
====================================================

Concrete sheaf over closed time intervals whose sections are
**manifold-valued** time series. The motivating case is two
orientation sensors (head IMU + camera tracker) reporting :math:`SO(3)`
elements over overlapping time windows, but the implementation is
generic over any :class:`Manifold
<codynamic_sensor_data.core.manifold.Manifold>`.

This module exists in part to make the *gluing trickiness* explicit.
For real-valued sections (``IntervalSheaf``) "agree on overlap" plus
"average the values" is benign. For manifold-valued sections,
averaging in the ambient embedding leaves the manifold; the natural
substitute is the **Fréchet (Karcher) mean**

.. math::

    \\bar{x} = \\arg\\min_x \\sum_i d(x, x_i)^2,

which is *unique* only when the points lie within a geodesic ball of
radius less than half the injectivity radius of the manifold (for
:math:`SO(3)`, this is :math:`\\pi/2`). Outside that ball the iteration
can land on different local minima depending on initialization. Since
ground-truth sensor readings that "agree on overlap at tolerance
:math:`\\epsilon`" are by definition within an :math:`\\epsilon`-ball,
this constraint is automatically satisfied for any practical
:math:`\\epsilon`.

The :class:`ManifoldSectionSheaf` accepts a ``glue_strategy``
parameter --- the default is the Fréchet mean iteration, but the
user can substitute "pick the first section as canonical
representative" or anything else.

Agreement is geodesic distance: two sections agree on an overlap if
they share timestamps (within ``sample_match_tol``) and their values
at each shared time are within tolerance ``tol`` in the manifold's
geodesic metric :math:`d(p, q) = \\|\\log_p q\\|`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Mapping, Sequence

import numpy as np

from ..core.manifold import Manifold
from ..core.sheaf import GluingFailure
from .interval_sheaf import Interval

__all__ = [
    "StampedManifoldSection",
    "ManifoldSectionSheaf",
    "frechet_mean",
    "first_representative",
]


@dataclass(frozen=True)
class StampedManifoldSection:
    """
    A manifold-valued time series sampled on a finite grid.

    Attributes
    ----------
    ts
        1-D array of timestamps, non-decreasing.
    points
        Sequence of manifold points, parallel to ``ts``. The points
        are not numpy-array-shape-checked here because manifold
        elements may be arbitrary objects (3x3 rotation matrix, 4x4
        pose, Lie algebra element, ...). Validation is downstream.
    """

    ts: np.ndarray
    points: tuple  # tuple[X, ...]

    def __post_init__(self) -> None:
        if self.ts.ndim != 1:
            raise ValueError(f"ts must be 1-D, got {self.ts.shape}")
        if len(self.ts) != len(self.points):
            raise ValueError(
                f"ts/points length mismatch: {len(self.ts)} vs {len(self.points)}"
            )
        if not np.all(np.diff(self.ts) >= 0):
            raise ValueError("ts must be non-decreasing")


# --- gluing strategies ----------------------------------------------------


def frechet_mean(
    points: Sequence,
    manifold: Manifold,
    *,
    max_iters: int = 30,
    tol: float = 1e-12,
):
    """
    Fréchet (Karcher) mean on a manifold.

    Iterates :math:`\\bar{x} \\leftarrow \\exp_{\\bar{x}}\\!\\bigl(
    \\frac{1}{n}\\sum_i \\log_{\\bar{x}}(x_i)\\bigr)` until the
    weighted tangent residual is below ``tol`` or ``max_iters`` is
    reached.

    Initialization is the first input point; for points within the
    injectivity radius, this converges in a handful of iterations.
    Outside that radius the result depends on initialization ---
    surface this honestly to the caller via documentation rather than
    hiding it.
    """
    if len(points) == 0:
        raise ValueError("frechet_mean: empty input")
    if len(points) == 1:
        return points[0]
    x = points[0]
    n = manifold.dim()
    for _ in range(max_iters):
        v_bar = np.zeros(n)
        for p in points:
            v_bar = v_bar + manifold.log(x, p)
        v_bar = v_bar / float(len(points))
        x = manifold.exp(x, v_bar)
        if float(np.linalg.norm(v_bar)) < tol:
            break
    return x


def first_representative(points: Sequence, manifold: Manifold):
    """
    Trivial gluing: declare the first agreeing section the canonical
    global section.

    The most honest choice when sensors are taken as ground truth ---
    if all sections agree on overlap to tolerance, picking any one
    gives a global section accurate to that tolerance. No iteration,
    no ambiguity, no implicit "mean" semantics smuggled in.
    """
    if len(points) == 0:
        raise ValueError("first_representative: empty input")
    return points[0]


# --- the sheaf ------------------------------------------------------------


class ManifoldSectionSheaf:
    """
    Sheaf of manifold-valued time series over closed real intervals.

    Parameters
    ----------
    manifold
        The manifold all section points live on.
    tol
        Tolerance for agreement on overlap, measured as geodesic
        distance :math:`d(p, q) = \\|\\log_p q\\|`. Default ``1e-3``.
    sample_match_tol
        Tolerance when matching timestamps between sections. ``0.0``
        requires exactly equal timestamps; positive values let
        near-but-not-equal grids align.
    glue_strategy
        Function ``(points, manifold) -> point`` that picks the
        canonical glued value when sections agree. Defaults to
        :func:`frechet_mean`. Pass :func:`first_representative` for
        the no-averaging-on-manifold convention, or your own.

    Notes
    -----
    The deliberate split between agreement (a metric question) and
    gluing (a construction question) is precisely the place where
    the sheaf abstraction earns its keep on manifolds: failure of
    agreement raises :class:`GluingFailure
    <codynamic_sensor_data.core.sheaf.GluingFailure>` --- a structural
    obstruction, not a numerical fudge.
    """

    def __init__(
        self,
        manifold: Manifold,
        tol: float = 1e-3,
        sample_match_tol: float = 0.0,
        glue_strategy: Callable[[Sequence, Manifold], object] | None = None,
    ) -> None:
        self.manifold = manifold
        self.tol = tol
        self.sample_match_tol = sample_match_tol
        self.glue_strategy = glue_strategy or frechet_mean

    # --- presheaf operations -------------------------------------------

    def restrict(
        self, section: StampedManifoldSection, sub_region: Interval
    ) -> StampedManifoldSection:
        if sub_region.is_empty():
            return StampedManifoldSection(ts=np.empty(0), points=())
        mask = (section.ts >= sub_region.lo) & (section.ts <= sub_region.hi)
        kept_ts = section.ts[mask]
        kept_pts = tuple(p for p, m in zip(section.points, mask) if bool(m))
        return StampedManifoldSection(ts=kept_ts, points=kept_pts)

    # --- sheaf operations ----------------------------------------------

    def agree(
        self,
        s1: StampedManifoldSection,
        s2: StampedManifoldSection,
        overlap: Interval,
    ) -> bool:
        if overlap.is_empty():
            return True
        r1 = self.restrict(s1, overlap)
        r2 = self.restrict(s2, overlap)
        if len(r1.ts) == 0 or len(r2.ts) == 0:
            return True
        for t1, p1 in zip(r1.ts, r1.points):
            j = self._closest_index(r2.ts, float(t1))
            if j < 0:
                return False
            if abs(float(r2.ts[j]) - float(t1)) > self.sample_match_tol:
                return False
            d = float(np.linalg.norm(self.manifold.log(p1, r2.points[j])))
            if d > self.tol:
                return False
        return True

    def glue(
        self, sections: Mapping[Interval, StampedManifoldSection]
    ) -> StampedManifoldSection:
        regions = list(sections.keys())
        # Pairwise agreement check on overlaps. Failure raises.
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                ov = regions[i].intersect(regions[j])
                if ov.is_empty():
                    continue
                s_i = sections[regions[i]]
                s_j = sections[regions[j]]
                if not self.agree(s_i, s_j, ov):
                    raise GluingFailure(
                        region_a=regions[i],
                        region_b=regions[j],
                        section_a=s_i,
                        section_b=s_j,
                        overlap=ov,
                    )
        # Stitch: collect all (t, p) pairs, sort, dedupe-by-tolerance via the
        # gluing strategy.
        all_t: list[float] = []
        all_pts: list = []
        for region, sec in sections.items():
            all_t.extend([float(t) for t in sec.ts])
            all_pts.extend(list(sec.points))
        if not all_t:
            return StampedManifoldSection(ts=np.empty(0), points=())
        order = sorted(range(len(all_t)), key=lambda k: all_t[k])
        ts_sorted = [all_t[k] for k in order]
        pts_sorted = [all_pts[k] for k in order]
        out_ts: list[float] = []
        out_pts: list = []
        i = 0
        n = len(ts_sorted)
        while i < n:
            j = i
            while j + 1 < n and (ts_sorted[j + 1] - ts_sorted[i]) <= self.sample_match_tol:
                j += 1
            cluster = pts_sorted[i : j + 1]
            out_ts.append(ts_sorted[i])
            out_pts.append(self.glue_strategy(cluster, self.manifold))
            i = j + 1
        return StampedManifoldSection(
            ts=np.asarray(out_ts), points=tuple(out_pts)
        )

    # --- helpers -------------------------------------------------------

    @staticmethod
    def _closest_index(ts: np.ndarray, t: float) -> int:
        if len(ts) == 0:
            return -1
        return int(np.argmin(np.abs(ts - t)))
