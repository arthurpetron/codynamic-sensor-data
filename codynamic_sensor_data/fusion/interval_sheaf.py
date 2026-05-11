"""
codynamic_sensor_data.fusion.interval_sheaf
============================================

Concrete sheaf over closed time intervals.

Reference implementation of the :class:`Sheaf
<codynamic_sensor_data.core.sheaf.Sheaf>` protocol where:

* **Regions** are closed intervals :math:`[a, b] \\subset \\mathbb{R}`,
  represented by :class:`Interval`.
* **Sections** over an interval are scalar-valued (or vector-valued)
  *functions of time* sampled on a finite grid within the interval,
  represented by :class:`SampledSection`.
* **Restriction** crops samples to a sub-interval.
* **Agreement on overlap** is approximate equality of the section
  values on the (intersection of the two grids), with a tolerance
  parameter.
* **Gluing** stitches sections by taking each region's samples and
  averaging on shared timestamps. (Averaging is well-defined on a
  *gluing-success path*; we never reach the average if agreement fails
  --- :class:`GluingFailure
  <codynamic_sensor_data.core.sheaf.GluingFailure>` is raised first.)

Use this as the model for fusing two ground-truth time-series sensors
that record overlapping windows of the same signal. For higher-
dimensional region types (space-time boxes, manifolds with charts)
the same pattern generalizes: implement ``intersect`` / ``is_empty``
on your region type, ``restrict`` / ``agree`` / ``glue`` on your
section type, and you have a sheaf.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ..core.sheaf import GluingFailure

__all__ = [
    "Interval",
    "SampledSection",
    "IntervalSheaf",
]


@dataclass(frozen=True)
class Interval:
    """Closed real interval ``[lo, hi]``."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError(
                f"Interval requires lo <= hi, got [{self.lo}, {self.hi}]"
            )

    def intersect(self, other: "Interval") -> "Interval":
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        if lo > hi:
            # Represent the empty intersection canonically.
            return Interval(0.0, 0.0)._as_empty()
        return Interval(lo, hi)

    def _as_empty(self) -> "Interval":
        return _EMPTY

    def is_empty(self) -> bool:
        return self is _EMPTY


_EMPTY = Interval.__new__(Interval)
object.__setattr__(_EMPTY, "lo", 1.0)
object.__setattr__(_EMPTY, "hi", 0.0)


@dataclass(frozen=True)
class SampledSection:
    """
    A function-of-time sampled on a finite grid.

    ``ts`` and ``ys`` are equal-length arrays. ``ys`` may be 1-D
    (scalar-valued) or 2-D (vector-valued, one row per timestamp).
    """

    ts: np.ndarray
    ys: np.ndarray

    def __post_init__(self) -> None:
        if self.ts.ndim != 1:
            raise ValueError(f"ts must be 1-D, got {self.ts.shape}")
        if self.ys.shape[0] != self.ts.shape[0]:
            raise ValueError(
                f"ts/ys length mismatch: {self.ts.shape} vs {self.ys.shape}"
            )
        if not np.all(np.diff(self.ts) >= 0):
            raise ValueError("ts must be non-decreasing")


class IntervalSheaf:
    """
    Sheaf of sampled time-series over closed real intervals.

    Parameters
    ----------
    tol : float
        Tolerance for :meth:`agree`. Two sections agree on an overlap if
        their values at shared timestamps differ by at most ``tol`` in
        the sup (infinity) norm. The default is conservative ---
        calibration in your application will dictate the right value.
    sample_match_tol : float
        Tolerance when matching timestamps between two sections (their
        grids may not align exactly). Defaults to ``0.0``: only exactly-
        equal timestamps are compared. Set to a positive value when
        sensors sample on near-but-not-equal grids.
    """

    def __init__(
        self,
        tol: float = 1e-3,
        sample_match_tol: float = 0.0,
    ) -> None:
        self.tol = tol
        self.sample_match_tol = sample_match_tol

    # --- presheaf operations -------------------------------------------

    def restrict(
        self,
        section: SampledSection,
        sub_region: Interval,
    ) -> SampledSection:
        if sub_region.is_empty():
            return SampledSection(
                ts=np.empty(0),
                ys=np.empty((0,) + section.ys.shape[1:]),
            )
        mask = (section.ts >= sub_region.lo) & (section.ts <= sub_region.hi)
        return SampledSection(ts=section.ts[mask], ys=section.ys[mask])

    # --- sheaf operations ----------------------------------------------

    def agree(
        self,
        s1: SampledSection,
        s2: SampledSection,
        overlap: Interval,
    ) -> bool:
        if overlap.is_empty():
            return True
        r1 = self.restrict(s1, overlap)
        r2 = self.restrict(s2, overlap)
        # Match timestamps. We check both directions: every t in r1
        # must have a partner in r2 within sample_match_tol, and the
        # corresponding values agree within tol.
        if len(r1.ts) == 0 or len(r2.ts) == 0:
            # No common samples on the overlap --- trivially agree.
            # (Whether absence of overlapping samples should itself be
            # surprising is a policy decision; we don't enforce it here.)
            return True
        for t1, y1 in zip(r1.ts, r1.ys):
            j = self._closest_index(r2.ts, t1)
            if j < 0:
                return False
            if abs(r2.ts[j] - t1) > self.sample_match_tol:
                return False
            if np.max(np.abs(np.asarray(r2.ys[j]) - np.asarray(y1))) > self.tol:
                return False
        return True

    def glue(
        self,
        sections: Mapping[Interval, SampledSection],
    ) -> SampledSection:
        regions = list(sections.keys())
        # Verify pairwise agreement on overlaps. Raise the *first*
        # failure encountered; downstream surprisal handler decides
        # which sensor to flag.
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
        # Stitch by concatenation, dedup-averaging where timestamps
        # coincide. Since we passed the agreement test, the average is
        # well-defined and agrees with each contributing sample within
        # ``tol``.
        all_ts: list[np.ndarray] = []
        all_ys: list[np.ndarray] = []
        for region, sec in sections.items():
            all_ts.append(sec.ts)
            all_ys.append(sec.ys)
        ts = np.concatenate(all_ts) if all_ts else np.empty(0)
        ys = np.concatenate(all_ys) if all_ys else np.empty(0)
        if ts.size == 0:
            return SampledSection(ts=ts, ys=ys)
        order = np.argsort(ts, kind="stable")
        ts = ts[order]
        ys = ys[order]
        # Group by tolerance-equivalent timestamp.
        out_ts: list[float] = []
        out_ys: list[np.ndarray] = []
        i = 0
        n = len(ts)
        while i < n:
            j = i
            while j + 1 < n and (ts[j + 1] - ts[i]) <= self.sample_match_tol:
                j += 1
            out_ts.append(float(ts[i]))
            out_ys.append(np.mean(ys[i : j + 1], axis=0))
            i = j + 1
        return SampledSection(
            ts=np.asarray(out_ts),
            ys=np.asarray(out_ys),
        )

    # --- helpers --------------------------------------------------------

    @staticmethod
    def _closest_index(ts: np.ndarray, t: float) -> int:
        if len(ts) == 0:
            return -1
        idx = int(np.argmin(np.abs(ts - t)))
        return idx
