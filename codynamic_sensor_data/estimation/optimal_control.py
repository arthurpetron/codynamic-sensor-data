"""
codynamic_sensor_data.estimation.optimal_control
=================================================

Optimal-control reference estimator: linear-Gaussian Kalman filter
with RTS smoother.

Treats the simulator as a feedback system in standard state-space
form. Continuous-time model:

.. math::

    \\dot{x}(t) &= A\\, x(t) + B\\, u(t) + w(t),
        \\quad w \\sim \\mathcal{N}(0, Q_c),\\\\
    y(t) &= H\\, x(t) + v(t),
        \\quad v \\sim \\mathcal{N}(0, R).

Discrete time is recovered by sampling at observation timestamps; the
state-transition matrix over an interval :math:`\\Delta t` is :math:`F =
e^{A \\Delta t}` (computed via :func:`scipy.linalg.expm` if available,
else first-order Euler --- see the implementation note in
:meth:`LinearGaussianEstimator._discretize`). Process noise is
discretized as :math:`Q = Q_c\\, \\Delta t` to first order.

Forward pass: standard Kalman filter, control inputs applied as
zero-order hold between recorded ``ControlInput`` events.

Backward pass: Rauch--Tung--Striebel smoother, giving
:math:`\\hat{x}(t \\mid \\text{all data})` for any :math:`t` within the
observed window. *This is the rewindable query* --- inserting a late
observation at :math:`t_0 < t_{\\text{now}}` and re-smoothing yields the
same answer as if the observation had arrived in order.

Why this resolves the rewind-boundary problem
----------------------------------------------

Past control inputs are part of the data the smoother integrates
against. They are evidence about :math:`u(t)`, never revised. Sensor
data is evidence about :math:`y(t) = H x(t) + v`. Smoothing finds the
posterior on :math:`x(t)` that best explains *both* under the model.
There is no contradiction to resolve at the actuation boundary; the
math just works.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Iterable, TypeVar

import numpy as np

from ..core.belief import Belief, GaussianBelief
from ..core.history import DataProvider, Stamped
from ..core.time import FloatTime, TimeProto

__all__ = [
    "LinearGaussianModel",
    "LinearGaussianEstimator",
]

Tm = TypeVar("Tm", bound=TimeProto)


def _expm(M: np.ndarray) -> np.ndarray:
    """Matrix exponential. Uses :mod:`scipy.linalg.expm` when available,
    otherwise falls back to a Padé-style approximation through
    :func:`numpy.linalg.matrix_power` plus Taylor truncation."""
    try:
        from scipy.linalg import expm  # type: ignore
        return expm(M)
    except ImportError:
        # Truncated series. Adequate for small ||M dt||; users with
        # stiff systems should install scipy.
        result = np.eye(M.shape[0])
        term = np.eye(M.shape[0])
        for k in range(1, 20):
            term = term @ M / k
            result = result + term
        return result


def _to_float(t: TimeProto) -> float:
    """Coerce a :class:`TimeProto` value to a scalar duration / instant.

    The estimator operates internally on real-valued time; ``Tm`` is
    only required to be totally ordered with arithmetic, so we coerce
    via ``float()`` if defined, else via the ``mu`` attribute of an
    uncertain time (taking the mean as the operating point)."""
    if hasattr(t, "mu"):
        return float(t.mu)  # type: ignore[arg-type]
    return float(t)  # type: ignore[arg-type]


@dataclass(frozen=True)
class LinearGaussianModel:
    """
    Continuous-time linear-Gaussian system.

    Parameters
    ----------
    A : (n, n) ndarray
        Drift / dynamics matrix.
    B : (n, m) ndarray or None
        Control-input matrix. ``None`` means no control coupling.
    H : (p, n) ndarray
        Observation matrix.
    Q_c : (n, n) ndarray
        Continuous-time process-noise spectral density (PSD matrix).
    R : (p, p) ndarray
        Discrete-time measurement-noise covariance.
    """

    A: np.ndarray
    B: np.ndarray | None
    H: np.ndarray
    Q_c: np.ndarray
    R: np.ndarray

    def __post_init__(self) -> None:
        n = self.A.shape[0]
        if self.A.shape != (n, n):
            raise ValueError(f"A must be square, got {self.A.shape}")
        if self.Q_c.shape != (n, n):
            raise ValueError(f"Q_c must be ({n},{n}), got {self.Q_c.shape}")
        if self.H.shape[1] != n:
            raise ValueError(
                f"H second dim must be {n}, got {self.H.shape}"
            )
        p = self.H.shape[0]
        if self.R.shape != (p, p):
            raise ValueError(f"R must be ({p},{p}), got {self.R.shape}")
        if self.B is not None and self.B.shape[0] != n:
            raise ValueError(
                f"B first dim must be {n}, got {self.B.shape}"
            )

    @property
    def state_dim(self) -> int:
        return self.A.shape[0]

    @property
    def obs_dim(self) -> int:
        return self.H.shape[0]


class LinearGaussianEstimator(Generic[Tm]):
    """
    Linear-Gaussian Kalman filter + RTS smoother.

    Implements the :class:`Estimator
    <codynamic_sensor_data.core.simulator.Estimator>` protocol. Time is
    coerced to ``float`` internally; the public surface remains
    parameterized over ``Tm``.
    """

    def __init__(self, model: LinearGaussianModel) -> None:
        self.model = model

    # --- core operations ------------------------------------------------

    def predict(
        self,
        belief: Belief,
        dt: Tm,
        u: np.ndarray | None,
    ) -> GaussianBelief:
        if not isinstance(belief, GaussianBelief):
            raise TypeError(
                f"LinearGaussianEstimator requires GaussianBelief, "
                f"got {type(belief).__name__}"
            )
        dt_f = _to_float(dt)
        F, Bd, Q = self._discretize(dt_f)
        mu = F @ belief.mu
        if u is not None and Bd is not None:
            mu = mu + Bd @ u
        cov = F @ belief.cov @ F.T + Q
        return GaussianBelief(mu=mu, cov=cov)

    def update(
        self,
        belief: Belief,
        obs: np.ndarray,
        t: Tm,
    ) -> GaussianBelief:
        if not isinstance(belief, GaussianBelief):
            raise TypeError(
                f"LinearGaussianEstimator requires GaussianBelief, "
                f"got {type(belief).__name__}"
            )
        H, R = self.model.H, self.model.R
        innovation = obs - H @ belief.mu
        S = H @ belief.cov @ H.T + R
        K = belief.cov @ H.T @ np.linalg.inv(S)
        n = belief.dim
        mu = belief.mu + K @ innovation
        cov = (np.eye(n) - K @ H) @ belief.cov
        # Symmetrize to keep covariance numerically PSD.
        cov = 0.5 * (cov + cov.T)
        return GaussianBelief(mu=mu, cov=cov)

    def smooth(
        self,
        observations: DataProvider,
        controls: DataProvider,
        t_query: Tm,
        prior: Belief,
    ) -> GaussianBelief:
        """
        Optimal estimate of the state at ``t_query`` given all
        currently-available observations and control inputs.

        Strategy: forward Kalman pass over the merged event stream
        (observations and control changes), then RTS backward pass to
        ``t_query``.
        """
        if not isinstance(prior, GaussianBelief):
            raise TypeError("prior must be a GaussianBelief")

        events = self._merge_events(observations, controls)
        if not events:
            return prior

        t_query_f = _to_float(t_query)

        # Forward pass: collect each event's predicted/posterior belief,
        # transition from the prior event, and control active after the event.
        forward: list[
            tuple[
                float,
                GaussianBelief,
                GaussianBelief,
                np.ndarray,
                np.ndarray | None,
            ]
        ] = []
        belief: GaussianBelief = prior
        u_current: np.ndarray | None = None
        t_prev = _to_float(events[0][0])
        # Roll the prior forward to the first event time only if there's
        # a positive gap; otherwise treat prior as held at events[0][0].
        for (t_evt, kind, payload) in events:
            t_evt_f = _to_float(t_evt)
            dt = t_evt_f - t_prev
            if dt > 0:
                F, Bd, Q = self._discretize(dt)
                mu = F @ belief.mu
                if u_current is not None and Bd is not None:
                    mu = mu + Bd @ u_current
                cov = F @ belief.cov @ F.T + Q
                belief_pred = GaussianBelief(mu=mu, cov=cov)
            else:
                F = np.eye(self.model.state_dim)
                belief_pred = belief
            if kind == "obs":
                belief_post = self.update(belief_pred, payload, t_evt)
            else:  # control
                belief_post = belief_pred
                u_current = payload
            forward.append((t_evt_f, belief_pred, belief_post, F, u_current))
            belief = belief_post
            t_prev = t_evt_f

        # If t_query is at or beyond the latest event, the filter
        # estimate is also the smoothed estimate (no future data to
        # incorporate). Roll forward if needed.
        latest_t = forward[-1][0]
        if t_query_f >= latest_t:
            dt = t_query_f - latest_t
            if dt > 0:
                F, Bd, Q = self._discretize(dt)
                mu = F @ belief.mu
                if u_current is not None and Bd is not None:
                    mu = mu + Bd @ u_current
                cov = F @ belief.cov @ F.T + Q
                return GaussianBelief(mu=mu, cov=cov)
            return belief

        # Backward RTS pass from latest event back to first event whose
        # time is <= t_query.
        smoothed = [forward[-1][2]]
        for k in range(len(forward) - 2, -1, -1):
            t_k, _, post_k, _, _ = forward[k]
            _, pred_kp1, _, F_kp1, _ = forward[k + 1]
            P_pred_inv = np.linalg.inv(pred_kp1.cov)
            C = post_k.cov @ F_kp1.T @ P_pred_inv
            mu = post_k.mu + C @ (smoothed[-1].mu - pred_kp1.mu)
            cov = post_k.cov + C @ (smoothed[-1].cov - pred_kp1.cov) @ C.T
            cov = 0.5 * (cov + cov.T)
            smoothed.append(GaussianBelief(mu=mu, cov=cov))
        smoothed.reverse()

        # Find the bracketing pair around t_query and interpolate by a
        # one-step prediction from the nearest preceding smoothed
        # estimate.
        for k, (t_k, _, _, _, _) in enumerate(forward):
            if t_k >= t_query_f:
                if k == 0:
                    return smoothed[0]
                t_prev = forward[k - 1][0]
                u_interval = forward[k - 1][4]
                dt = t_query_f - t_prev
                if dt <= 0:
                    return smoothed[k - 1]
                F, Bd, Q = self._discretize(dt)
                mu = F @ smoothed[k - 1].mu
                if u_interval is not None and Bd is not None:
                    mu = mu + Bd @ u_interval
                cov = F @ smoothed[k - 1].cov @ F.T + Q
                return GaussianBelief(mu=mu, cov=cov)

        # Should be unreachable given the latest_t check above.
        return smoothed[-1]

    # --- internals ------------------------------------------------------

    def _discretize(
        self, dt: float
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Discretize the continuous-time model over interval ``dt``.

        Uses the matrix exponential for ``F = exp(A dt)`` when
        available; first-order Euler for ``B`` and ``Q``. Sufficient
        for the reference estimator; users with stiff or strongly
        time-varying systems should subclass and override."""
        A, B, Q_c = self.model.A, self.model.B, self.model.Q_c
        F = _expm(A * dt)
        Bd = B * dt if B is not None else None
        Q = Q_c * dt
        return F, Bd, Q

    @staticmethod
    def _merge_events(
        observations: DataProvider,
        controls: DataProvider,
    ) -> list[tuple[TimeProto, str, np.ndarray]]:
        """Merge observation and control histories into one
        time-ordered event stream tagged ``"obs"`` or ``"ctrl"``.

        Within a single timestamp, controls are applied before
        observations --- the convention matching :math:`u(t^-)
        \\to y(t)`."""
        obs_events: Iterable[Stamped] = observations.history(
            _LOWEST, _HIGHEST
        ) if hasattr(observations, "history") else []
        ctrl_events: Iterable[Stamped] = controls.history(
            _LOWEST, _HIGHEST
        ) if hasattr(controls, "history") else []
        merged: list[tuple[TimeProto, str, np.ndarray]] = []
        for s in obs_events:
            merged.append((s.t, "obs", s.value))
        for s in ctrl_events:
            merged.append((s.t, "ctrl", s.value))
        merged.sort(key=lambda e: (_to_float(e[0]), 0 if e[1] == "ctrl" else 1))
        return merged


# Sentinels for "all of history" range queries. Concrete time types
# generally compare against these via numeric coercion.
class _Lowest:
    def __lt__(self, other) -> bool:
        return True
    def __le__(self, other) -> bool:
        return True
    def __gt__(self, other) -> bool:
        return False
    def __ge__(self, other) -> bool:
        return False


class _Highest:
    def __lt__(self, other) -> bool:
        return False
    def __le__(self, other) -> bool:
        return False
    def __gt__(self, other) -> bool:
        return True
    def __ge__(self, other) -> bool:
        return True


_LOWEST = _Lowest()
_HIGHEST = _Highest()
