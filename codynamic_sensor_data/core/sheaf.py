"""
codynamic_sensor_data.core.sheaf
=================================

Sheaf gluing for sensor fusion.

Sensors are *ground truth*. Each sensor produces a local section of a
sheaf :math:`F` over the simulator's domain --- a region of space-time,
of state space, or of some product. The simulator's job is to glue
these local sections into a global section.

Formal statement
----------------

A **presheaf** :math:`F` on a topological space :math:`X` assigns to
each open set :math:`U \\subseteq X` a set :math:`F(U)` of *sections*
and to each inclusion :math:`V \\subseteq U` a *restriction map*
:math:`\\rho^U_V : F(U) \\to F(V)` satisfying functoriality:

.. math::

    \\rho^V_W \\circ \\rho^U_V = \\rho^U_W
    \\qquad \\text{for } W \\subseteq V \\subseteq U.

A **sheaf** is a presheaf satisfying the *gluing axiom*: given an open
cover :math:`\\{U_i\\}` of :math:`U` and sections :math:`s_i \\in F(U_i)`
that pairwise agree on overlaps,

.. math::

    \\rho^{U_i}_{U_i \\cap U_j}(s_i)
    = \\rho^{U_j}_{U_i \\cap U_j}(s_j),

there exists a unique :math:`s \\in F(U)` whose restriction to each
:math:`U_i` recovers :math:`s_i`.

Connection to surprisal
-----------------------

The gluing axiom is precisely "if sensors agree on overlap, they fuse
uniquely." When the axiom *fails* --- sections do not agree on overlap
--- the ground-truth sensor assumption is forfeit for at least one
contributing sensor. This is the :class:`MISALIGNED
<codynamic_sensor_data.core.surprisal.SurprisalCause>` regime in the
surprisal module: a topological obstruction to fusion, not a sensor
model question.

The library does not silently average disagreeing sensors. It raises
:class:`GluingFailure` and lets the surprisal handler decide.
"""

from __future__ import annotations

from typing import Generic, Mapping, Protocol, TypeVar, runtime_checkable

__all__ = [
    "Region",
    "Presheaf",
    "Sheaf",
    "GluingFailure",
]

R = TypeVar("R")  # region type (e.g. an interval, a polytope, a graph node)
T = TypeVar("T")  # section type (e.g. a sensor reading, a belief, a function)


@runtime_checkable
class Region(Protocol):
    """
    Region of the simulator's domain.

    The minimal requirement is that regions can be intersected
    (yielding a possibly-empty region) and tested for emptiness.
    Concrete examples: a closed time interval, a 2-D polytope, a node
    in a region adjacency graph.
    """

    def intersect(self, other: "Region") -> "Region": ...
    def is_empty(self) -> bool: ...


@runtime_checkable
class Presheaf(Protocol, Generic[R, T]):
    """
    Presheaf :math:`F: \\text{regions} \\to \\text{sections}`.

    Required operation: ``restrict(section, sub_region)``, the map
    :math:`\\rho^U_V : F(U) \\to F(V)` for :math:`V \\subseteq U`.

    Functoriality is a *law*, not enforced by the protocol --- but it
    is checked in ``tests/test_sheaf_laws.py`` for every concrete
    implementation shipped with the library.
    """

    def restrict(self, section: T, sub_region: R) -> T: ...


@runtime_checkable
class Sheaf(Protocol, Generic[R, T]):
    """
    Sheaf: presheaf plus gluing.

    Implementations must additionally provide :meth:`agree` (an
    equivalence-like relation on sections over a shared overlap) and
    :meth:`glue` (the unique global section guaranteed by the gluing
    axiom when sections agree).

    Laws
    ----

    * **Restriction is functorial.**
      :math:`\\rho^V_W \\circ \\rho^U_V = \\rho^U_W` for :math:`W \\subseteq V \\subseteq U`.
    * **Agreement is symmetric and reflexive on overlaps.**
      :math:`\\text{agree}(s, s, U) = \\top`,
      :math:`\\text{agree}(s_1, s_2, U) = \\text{agree}(s_2, s_1, U)`.
    * **Gluing is sound.** If sections agree pairwise on every overlap of
      an open cover, ``glue`` produces a global section whose restriction
      to each cover element recovers the original section.
    """

    def restrict(self, section: T, sub_region: R) -> T: ...

    def agree(self, s1: T, s2: T, overlap: R) -> bool:
        """
        Test whether two local sections agree on an overlap.

        For ground-truth sensors, equality up to a tolerance is the
        natural relation. Implementations may use a domain-specific
        equivalence (e.g. agreement modulo a known calibration offset).
        """
        ...

    def glue(self, sections: Mapping[R, T]) -> T:
        """
        Glue local sections into a global section.

        Precondition: for every pair of regions :math:`(U_i, U_j)` with
        non-empty overlap,

        .. math::

            \\text{agree}\\bigl(
                \\rho(s_i, U_i \\cap U_j),
                \\rho(s_j, U_i \\cap U_j),
                U_i \\cap U_j
            \\bigr).

        Violation is a *gluing failure* and must be surfaced via
        :class:`GluingFailure`, not silently averaged away.
        """
        ...


class GluingFailure(Exception):
    """
    Raised when sections fail to agree on an overlap.

    Carries the offending pair so that the surprisal handler can decide
    which sensor (if any) to flag as suspect, and emit a structured
    :class:`Surprisal
    <codynamic_sensor_data.core.surprisal.Surprisal>` event.
    """

    def __init__(
        self,
        region_a,
        region_b,
        section_a,
        section_b,
        overlap,
    ) -> None:
        super().__init__(
            f"Gluing failure: sections over {region_a!r} and "
            f"{region_b!r} disagree on overlap {overlap!r}."
        )
        self.region_a = region_a
        self.region_b = region_b
        self.section_a = section_a
        self.section_b = section_b
        self.overlap = overlap
