"""
codynamic_sensor_data.core.simulator
=====================================

The generic :class:`CodynamicSimulator`.

Parameterized over four type slots:

* ``Tm`` --- time type (must satisfy
  :class:`TimeProto <codynamic_sensor_data.core.time.TimeProto>`)
* ``S`` --- sensor observation type
* ``X`` --- state type (possibly on a manifold)
* ``A`` --- actuation type

The simulator is *agnostic* to any of these in particular; concrete
behavior comes from the protocols it composes:
:class:`DataProvider <codynamic_sensor_data.core.history.DataProvider>`,
:class:`Estimator`, :class:`Belief
<codynamic_sensor_data.core.belief.Belief>`.

Architectural commitment: optimal control framing
--------------------------------------------------

The simulator is treated as a feedback system in standard state-space
form,

.. math::

    \\dot{x}(t) &= f\\bigl(x(t), u(t), t\\bigr) + w(t),\\\\
    y(t) &= h\\bigl(x(t), t\\bigr) + v(t).

Past control inputs :math:`u(t)` are part of the *causal record*, not
predictions to be revised. The smoother integrates known inputs with
new evidence about outputs into one belief trajectory --- nothing to
clamp, penalize, or fork at the rewind boundary.

Surprisal detection
-------------------

If a list of detectors is provided at construction time, every
``ingest`` runs each detector against the incoming sample. Non-``None``
returns are entered into the surprisal log automatically. This makes
``UNRESPONSIVE`` (cadence) and ``DISCONTINUOUS`` (rate of change) into
*ambient* checks; ``MISALIGNED`` (sheaf gluing failure) is structural
and reported separately by the gluing code that catches it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Generic, List, Optional, Protocol, TypeVar, runtime_checkable

from .belief import Belief
from .history import DataProvider, History, Stamped
from .realtime import RealtimeLag, realtime_lag
from .surprisal import Surprisal, SurprisalLog
from .time import TimeProto

__all__ = [
    "ControlInput",
    "Estimator",
    "RewindEffort",
    "RewindBudget",
    "RewindBudgetPolicy",
    "DefaultRewindBudgetPolicy",
    "RewindEvent",
    "CodynamicSimulator",
]

Tm = TypeVar("Tm", bound=TimeProto)
S = TypeVar("S")
X = TypeVar("X")
A = TypeVar("A")


@dataclass(frozen=True)
class ControlInput(Generic[Tm, A]):
    """A control input that was actually applied at time ``t``.

    Recorded into the simulator's input history; *evidence about the
    system input*, not a prediction. The smoother integrates against
    these without ever revising them."""

    t: Tm
    u: A


class RewindEffort(Enum):
    """Recommended computational effort for reconciling a late sample."""

    LIGHT = "light"
    MEDIUM = "medium"
    HEAVY = "heavy"


@dataclass(frozen=True)
class RewindBudget:
    """
    Feedback-controlled compute budget for a rewind event.

    ``present_pull`` is the measured change at the former present.
    ``relative_pull`` normalizes that change by the size of the
    previous present mean when that is available. ``max_iterations`` is
    a policy hint for downstream iterative reconciliation: local
    correction for light pulls, deeper branch reconciliation for heavy
    pulls.
    """

    effort: RewindEffort
    present_pull: float | None
    relative_pull: float | None
    max_iterations: int


class RewindBudgetPolicy(Protocol):
    """Maps a measured late-sample pull into a compute budget."""

    def budget(self, before_present: Belief, after_present: Belief) -> RewindBudget:
        ...


class DefaultRewindBudgetPolicy:
    """
    Conservative default budgeter.

    The policy is intentionally simple and transparent: small present
    pulls get a light budget, moderate pulls get medium budget, and
    large pulls get heavy budget. Applications with real cost models
    can substitute a controller that budgets on wall time, actuator
    risk, or task context.
    """

    def __init__(
        self,
        *,
        light_pull: float = 1e-2,
        medium_pull: float = 1.0,
        light_iterations: int = 1,
        medium_iterations: int = 4,
        heavy_iterations: int = 16,
    ) -> None:
        self.light_pull = float(light_pull)
        self.medium_pull = float(medium_pull)
        self.light_iterations = int(light_iterations)
        self.medium_iterations = int(medium_iterations)
        self.heavy_iterations = int(heavy_iterations)

    def budget(self, before_present: Belief, after_present: Belief) -> RewindBudget:
        present_pull = _belief_distance(before_present, after_present)
        relative_pull = _relative_belief_distance(before_present, after_present)
        if present_pull is None:
            return RewindBudget(
                effort=RewindEffort.MEDIUM,
                present_pull=None,
                relative_pull=None,
                max_iterations=self.medium_iterations,
            )
        if present_pull <= self.light_pull:
            return RewindBudget(
                effort=RewindEffort.LIGHT,
                present_pull=present_pull,
                relative_pull=relative_pull,
                max_iterations=self.light_iterations,
            )
        if present_pull <= self.medium_pull:
            return RewindBudget(
                effort=RewindEffort.MEDIUM,
                present_pull=present_pull,
                relative_pull=relative_pull,
                max_iterations=self.medium_iterations,
            )
        return RewindBudget(
            effort=RewindEffort.HEAVY,
            present_pull=present_pull,
            relative_pull=relative_pull,
            max_iterations=self.heavy_iterations,
        )


@dataclass(frozen=True)
class RewindEvent(Generic[Tm, S, X]):
    """
    A late observation that forced the present belief to be recomputed.

    ``before_present`` is the belief at the former present before the
    late sample was inserted. ``after_present`` is the belief obtained
    by rewinding through the full causal history and predicting forward
    again. The pair is the first concrete "pull" between the old
    present thread and the late-arrival rewind thread.
    """

    sensor_id: str
    t: Tm
    observation: S
    present_t: Tm
    before_present: Belief[X]
    after_present: Belief[X]
    budget: RewindBudget | None = None
    evidence: Any = None


def _belief_distance(a: Belief, b: Belief) -> float | None:
    try:
        import numpy as np

        return float(np.linalg.norm(np.asarray(a.mean()) - np.asarray(b.mean())))
    except Exception:
        return None


def _relative_belief_distance(a: Belief, b: Belief) -> float | None:
    try:
        import numpy as np

        numerator = float(np.linalg.norm(np.asarray(a.mean()) - np.asarray(b.mean())))
        denominator = max(float(np.linalg.norm(np.asarray(a.mean()))), 1.0)
        return numerator / denominator
    except Exception:
        return None


@runtime_checkable
class Estimator(Protocol, Generic[Tm, S, X, A]):
    """Optimal-control flavored estimator protocol."""

    def predict(self, belief: Belief[X], dt: Tm, u: A | None) -> Belief[X]: ...
    def update(self, belief: Belief[X], obs: S, t: Tm) -> Belief[X]: ...
    def smooth(
        self,
        observations: DataProvider[Tm, S],
        controls: DataProvider[Tm, A],
        t_query: Tm,
        prior: Belief[X],
    ) -> Belief[X]: ...


@runtime_checkable
class _DetectorLike(Protocol):
    """Internal alias to avoid an import cycle with ``detectors``."""
    def observe(self, t, value, sensor_id: str): ...


class CodynamicSimulator(Generic[Tm, S, X, A]):
    """
    Generic codynamic simulator.

    Holds an observation history, a control-input history, a current
    belief, and an optional list of detectors that wire surprisal
    events into the log automatically.

    Parameters
    ----------
    estimator
        Anything implementing the :class:`Estimator` protocol.
    prior
        Initial belief about state.
    observations, controls
        Optional pre-populated histories. New histories are created if
        ``None``.
    surprisal_log
        Optional pre-existing log; new one created if ``None``.
    detectors
        Optional list of :class:`Detector
        <codynamic_sensor_data.detectors.protocol.Detector>` instances.
        Each detector is run on every ``ingest``; non-``None`` returns
        are recorded into ``surprisal_log``.
    """

    def __init__(
        self,
        estimator: Estimator[Tm, S, X, A],
        prior: Belief[X],
        observations: History[Tm, S] | None = None,
        controls: History[Tm, A] | None = None,
        surprisal_log: SurprisalLog[Tm, S] | None = None,
        detectors: Optional[List[_DetectorLike]] = None,
        run_detectors_on_late: bool = False,
        rewind_budget_policy: RewindBudgetPolicy | None = None,
    ) -> None:
        self._estimator = estimator
        self._prior = prior
        self._belief: Belief[X] = prior
        self._obs: History[Tm, S] = observations or History()
        self._ctrl: History[Tm, A] = controls or History()
        self._surprisal: SurprisalLog[Tm, S] = surprisal_log or SurprisalLog()
        self._detectors: list[_DetectorLike] = list(detectors) if detectors else []
        self._run_detectors_on_late = bool(run_detectors_on_late)
        self._rewinds: list[RewindEvent[Tm, S, X]] = []
        self._rewind_budget_policy = (
            rewind_budget_policy or DefaultRewindBudgetPolicy()
        )

    # --- ingestion -----------------------------------------------------

    def ingest(self, t: Tm, observation: S, sensor_id: str = "default") -> None:
        """Record a stamped sensor observation. Runs detectors and
        records any returned surprisal events automatically."""
        latest = self._obs.latest()
        is_late = latest is not None and t < latest.t
        before_present: Belief[X] | None = None
        present_t: Tm | None = None
        if is_late and latest is not None:
            present_t = latest.t
            before_present = self.state_at(present_t)

        self._obs.insert(Stamped(t=t, value=observation))

        if is_late and before_present is not None and present_t is not None:
            after_present = self.state_at(present_t)
            budget = self._rewind_budget_policy.budget(
                before_present,
                after_present,
            )
            self._rewinds.append(
                RewindEvent(
                    sensor_id=sensor_id,
                    t=t,
                    observation=observation,
                    present_t=present_t,
                    before_present=before_present,
                    after_present=after_present,
                    budget=budget,
                    evidence={
                        "kind": "late_observation",
                        "present_pull": budget.present_pull,
                        "relative_pull": budget.relative_pull,
                        "effort": budget.effort.value,
                        "max_iterations": budget.max_iterations,
                    },
                )
            )

        if is_late and not self._run_detectors_on_late:
            return

        for det in self._detectors:
            event = det.observe(t, observation, sensor_id)
            if event is not None:
                self._surprisal.record(event)

    def record_control(self, t: Tm, u: A) -> None:
        """Record a control input that was actually applied at ``t``.
        Evidence about the input, never revised."""
        self._ctrl.insert(Stamped(t=t, value=u))

    # --- queries -------------------------------------------------------

    def state_at(self, t_query: Tm) -> Belief[X]:
        return self._estimator.smooth(
            observations=self._obs,
            controls=self._ctrl,
            t_query=t_query,
            prior=self._prior,
        )

    def realtime_lag(
        self,
        wall_t: Tm,
        represented_t: Tm | None = None,
        *,
        epsilon: float = 0.005,
    ) -> RealtimeLag | None:
        """
        Signed lead/lag of the represented state relative to wall time.

        If ``represented_t`` is omitted, the latest observation time is
        used. Pass a future query time when displaying how far ahead a
        prediction thread is running.
        """
        if represented_t is None:
            latest = self._obs.latest()
            if latest is None:
                return None
            represented_t = latest.t
        return realtime_lag(represented_t, wall_t, epsilon=epsilon)

    def sample_actuation(
        self, t: Tm, control_law: Callable[[Belief[X], Tm], A],
    ) -> A:
        return control_law(self.state_at(t), t)

    # --- surprisal -----------------------------------------------------

    def report_surprisal(self, event: Surprisal[Tm, S]) -> None:
        """Surface a surprisal event from upstream detection that the
        simulator's auto-detectors don't see (e.g. sheaf gluing
        failure caught at the fusion layer)."""
        self._surprisal.record(event)

    @property
    def surprisal_log(self) -> SurprisalLog[Tm, S]:
        return self._surprisal

    @property
    def observations(self) -> History[Tm, S]:
        return self._obs

    @property
    def controls(self) -> History[Tm, A]:
        return self._ctrl

    @property
    def detectors(self) -> list[_DetectorLike]:
        return list(self._detectors)

    @property
    def rewinds(self) -> list[RewindEvent[Tm, S, X]]:
        return list(self._rewinds)
