"""
codynamic_sensor_data.estimation.ekf
=====================================

Manifold-aware extended Kalman filter and RTS smoother.

The :class:`ManifoldEKF` implements the
:class:`Estimator <codynamic_sensor_data.core.simulator.Estimator>`
protocol over an arbitrary manifold via the
:class:`Manifold <codynamic_sensor_data.core.manifold.Manifold>` slot.
For Euclidean state, the math collapses to the standard EKF; for
:math:`SO(3)` or :math:`SE(3)`, ``exp`` and ``log`` correctly handle
the Lie-group geometry.

Mathematical model
------------------

Discrete-time:

.. math::

    x_{k+1} &= f(x_k, u_k, \\Delta t_k)
        \\oplus w_k,
        \\quad w_k \\sim \\mathcal{N}(0, Q_k),\\\\
    y_k &= h(x_k) + v_k,
        \\quad v_k \\sim \\mathcal{N}(0, R).

Where :math:`\\oplus` denotes :math:`\\exp_x(\\cdot)` on the manifold.
:math:`F_k` is the Jacobian of :math:`f` with respect to a tangent
perturbation at :math:`x_k`; :math:`H_k` is the Jacobian of :math:`h`
with respect to a tangent perturbation at the current mean.

Predict
~~~~~~~

.. math::

    \\bar{x}^- &= f(\\bar{x}, u, \\Delta t),\\\\
    P^-       &= F P F^\\top + Q.

Update (innovation in measurement space, correction in tangent space)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

    z       &= y - h(\\bar{x}^-),\\\\
    S       &= H P^- H^\\top + R,\\\\
    K       &= P^- H^\\top S^{-1},\\\\
    \\delta &= K z,\\\\
    \\bar{x}^+ &= \\exp_{\\bar{x}^-}(\\delta),\\\\
    P^+ &= (I - K H) P^-.

RTS smoother on a manifold
--------------------------

The smoother uses the manifold versions of "subtract" (``log``) and
"add" (``exp``):

.. math::

    \\delta_{k+1} &= \\log_{\\bar{x}^-_{k+1}}\\bigl(\\bar{x}^s_{k+1}\\bigr),\\\\
    C_k &= P^+_k F_{k+1}^\\top (P^-_{k+1})^{-1},\\\\
    \\bar{x}^s_k &= \\exp_{\\bar{x}^+_k}\\!\\bigl(C_k\\, \\delta_{k+1}\\bigr),\\\\
    P^s_k &= P^+_k + C_k\\,(P^s_{k+1} - P^-_{k+1})\\,C_k^\\top.

This identifies the tangent space at :math:`\\bar{x}^+_k` with the
tangent space at :math:`\\bar{x}^-_{k+1}` via :math:`F_{k+1}` ---
first-order accurate in the geodesic distance between successive
estimates. For high-quality smoothing on a manifold with large
between-step rotations, parallel transport corrections would be
needed; in the regimes head-IMU-to-arm cares about, they are
negligible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

import numpy as np

from ..core.belief import Belief, ManifoldGaussian
from ..core.history import DataProvider, Stamped
from ..core.manifold import Manifold
from ..core.time import TimeProto

__all__ = ["EKFModel", "ManifoldEKF"]

Tm = TypeVar("Tm", bound=TimeProto)


def _to_float(t) -> float:
    if hasattr(t, "mu"):
        return float(t.mu)
    return float(t)


@dataclass
class EKFModel:
    """
    Plain-data description of a nonlinear system on a manifold.

    Parameters
    ----------
    manifold
        The state manifold. ``manifold.dim()`` defines the tangent
        dimension; covariances are :math:`(n, n)` with that ``n``.
    f
        Process model :math:`f(x, u, \\Delta t) \\to x'`. Returns the
        next manifold point given the current point, control, and
        elapsed time. ``u`` may be ``None``.
    h
        Observation model :math:`h(x) \\to \\mathbb{R}^p`.
    F_jac
        Tangent-space Jacobian of ``f`` at ``x``:
        :math:`F = \\partial f / \\partial \\delta x`. Shape
        :math:`(n, n)`.
    H_jac
        Tangent-space Jacobian of ``h`` at ``x``:
        :math:`H = \\partial h / \\partial \\delta x`. Shape
        :math:`(p, n)`.
    Q_fn
        Process-noise covariance as a function of ``dt``. ``dt -> Q``.
        Returning a constant is fine.
    R
        Measurement-noise covariance.
    obs_dim
        Dimension of the observation. Useful for sizing.
    """

    manifold: Manifold
    f: Callable[[Any, Any, float], Any]
    h: Callable[[Any], np.ndarray]
    F_jac: Callable[[Any, Any, float], np.ndarray]
    H_jac: Callable[[Any], np.ndarray]
    Q_fn: Callable[[float], np.ndarray]
    R: np.ndarray
    obs_dim: int


class ManifoldEKF(Generic[Tm]):
    """
    Extended Kalman filter and RTS smoother on a manifold.

    Implements the :class:`Estimator
    <codynamic_sensor_data.core.simulator.Estimator>` protocol with
    :class:`ManifoldGaussian` beliefs.
    """

    def __init__(self, model: EKFModel) -> None:
        self.model = model

    # --- core operations ------------------------------------------------

    def predict(
        self, belief: Belief, dt, u
    ) -> ManifoldGaussian:
        if not isinstance(belief, ManifoldGaussian):
            raise TypeError(
                f"ManifoldEKF requires ManifoldGaussian, got {type(belief).__name__}"
            )
        dt_f = _to_float(dt)
        x = belief.mean_point
        x_pred = self.model.f(x, u, dt_f)
        F = self.model.F_jac(x, u, dt_f)
        Q = self.model.Q_fn(dt_f)
        P_pred = F @ belief.cov @ F.T + Q
        P_pred = 0.5 * (P_pred + P_pred.T)
        return belief.with_mean(x_pred).with_cov(P_pred)

    def update(
        self, belief: Belief, obs: np.ndarray, t
    ) -> ManifoldGaussian:
        if not isinstance(belief, ManifoldGaussian):
            raise TypeError(
                f"ManifoldEKF requires ManifoldGaussian, got {type(belief).__name__}"
            )
        x = belief.mean_point
        h_pred = self.model.h(x)
        H = self.model.H_jac(x)
        innovation = np.asarray(obs) - h_pred
        S = H @ belief.cov @ H.T + self.model.R
        K = belief.cov @ H.T @ np.linalg.inv(S)
        delta = K @ innovation
        x_post = belief.manifold.exp(x, delta)
        n = belief.dim
        P_post = (np.eye(n) - K @ H) @ belief.cov
        P_post = 0.5 * (P_post + P_post.T)
        return belief.with_mean(x_post).with_cov(P_post)

    def smooth(
        self,
        observations: DataProvider,
        controls: DataProvider,
        t_query,
        prior: Belief,
    ) -> ManifoldGaussian:
        """
        Forward EKF + manifold-aware RTS smoother.

        Returns the smoothed belief at ``t_query``. Within-step
        interpolation (a query between two events) uses one EKF predict
        from the nearest preceding smoothed estimate.
        """
        if not isinstance(prior, ManifoldGaussian):
            raise TypeError("prior must be a ManifoldGaussian")

        events = self._merge_events(observations, controls)
        if not events:
            return prior

        t_query_f = _to_float(t_query)

        forward: list[
            tuple[float, ManifoldGaussian, ManifoldGaussian, np.ndarray, Any]
        ] = []
        belief: ManifoldGaussian = prior
        u_current = None
        t_prev = _to_float(events[0][0])
        for (t_evt, kind, payload) in events:
            t_evt_f = _to_float(t_evt)
            dt = t_evt_f - t_prev
            if dt > 0:
                belief_pred = self.predict(belief, dt, u_current)
                F = self.model.F_jac(belief.mean_point, u_current, dt)
            else:
                belief_pred = belief
                F = np.eye(belief.dim)
            if kind == "obs":
                belief_post = self.update(belief_pred, payload, t_evt)
            else:
                belief_post = belief_pred
                u_current = payload
            forward.append((t_evt_f, belief_pred, belief_post, F, u_current))
            belief = belief_post
            t_prev = t_evt_f

        latest_t = forward[-1][0]
        if t_query_f >= latest_t:
            dt = t_query_f - latest_t
            if dt > 0:
                return self.predict(belief, dt, u_current)
            return belief

        # Manifold RTS backward pass.
        smoothed: list[ManifoldGaussian] = [forward[-1][2]]
        for k in range(len(forward) - 2, -1, -1):
            _, _, post_k, _, _ = forward[k]
            _, pred_kp1, _, F_kp1, _ = forward[k + 1]
            P_pred_inv = np.linalg.inv(pred_kp1.cov)
            C = post_k.cov @ F_kp1.T @ P_pred_inv
            # Tangent-space difference between smoothed_{k+1} and pred_{k+1}.
            delta = self.model.manifold.log(
                pred_kp1.mean_point, smoothed[-1].mean_point
            )
            mu_smoothed = self.model.manifold.exp(post_k.mean_point, C @ delta)
            cov_smoothed = post_k.cov + C @ (smoothed[-1].cov - pred_kp1.cov) @ C.T
            cov_smoothed = 0.5 * (cov_smoothed + cov_smoothed.T)
            smoothed.append(
                post_k.with_mean(mu_smoothed).with_cov(cov_smoothed)
            )
        smoothed.reverse()

        # Locate t_query and interpolate via one predict.
        for k, (t_k, _, _, _, _) in enumerate(forward):
            if t_k >= t_query_f:
                if k == 0:
                    return smoothed[0]
                t_kp = forward[k - 1][0]
                u_interval = forward[k - 1][4]
                dt = t_query_f - t_kp
                if dt <= 0:
                    return smoothed[k - 1]
                return self.predict(smoothed[k - 1], dt, u_interval)
        return smoothed[-1]

    # --- internals ------------------------------------------------------

    @staticmethod
    def _merge_events(
        observations: DataProvider, controls: DataProvider
    ):
        obs_events = (
            observations.history(_LOWEST, _HIGHEST)
            if hasattr(observations, "history")
            else []
        )
        ctrl_events = (
            controls.history(_LOWEST, _HIGHEST)
            if hasattr(controls, "history")
            else []
        )
        merged: list = []
        for s in obs_events:
            merged.append((s.t, "obs", s.value))
        for s in ctrl_events:
            merged.append((s.t, "ctrl", s.value))
        merged.sort(key=lambda e: (_to_float(e[0]), 0 if e[1] == "ctrl" else 1))
        return merged


# Open-ended sentinels for "all of history" range queries.
class _Lowest:
    def __lt__(self, other) -> bool: return True
    def __le__(self, other) -> bool: return True
    def __gt__(self, other) -> bool: return False
    def __ge__(self, other) -> bool: return False


class _Highest:
    def __lt__(self, other) -> bool: return False
    def __le__(self, other) -> bool: return False
    def __gt__(self, other) -> bool: return True
    def __ge__(self, other) -> bool: return True


_LOWEST = _Lowest()
_HIGHEST = _Highest()
