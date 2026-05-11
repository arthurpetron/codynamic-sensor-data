"""
codynamic_sensor_data.estimation.ukf
=====================================

Manifold-aware unscented Kalman filter.

Sigma points are sampled in the tangent space at the current mean,
lifted to the manifold via :meth:`Manifold.exp`, propagated through
the (nonlinear, possibly non-differentiable) dynamics, and re-collected
into a new mean and tangent-space covariance via the **Fréchet mean**
iteration.

The UKF needs no Jacobians --- it is the right choice when ``f`` and
``h`` are non-differentiable, when their Jacobians are awkward to
write, or when local linearization is poor (large rotations between
samples).

Sigma-point parameters
----------------------

We use the scaled unscented transform (Julier & Uhlmann):

.. math::

    \\lambda = \\alpha^2 (n + \\kappa) - n.

with default :math:`\\alpha = 10^{-3}`, :math:`\\kappa = 0`,
:math:`\\beta = 2` (Gaussian-optimal). The sigma point at
:math:`i \\in \\{0, \\dots, 2n\\}` is

.. math::

    \\chi_0 &= \\bar{x},\\\\
    \\chi_i &= \\exp_{\\bar{x}}\\!\\bigl(\\sqrt{(n + \\lambda) P}\\, e_i\\bigr),
                \\quad i = 1, \\dots, n,\\\\
    \\chi_{n+i} &= \\exp_{\\bar{x}}\\!\\bigl(-\\sqrt{(n + \\lambda) P}\\, e_i\\bigr),
                \\quad i = 1, \\dots, n.

Smoothing
---------

We do not implement a manifold-RTS for the UKF in v0 ---
``smooth(t_query)`` reduces to the forward UKF estimate at the closest
prior event. A genuine manifold-aware unscented RTS exists in the
literature (see the references) and can be slotted in later.

References
----------

Hertzberg et al., *Integrating generic sensor fusion algorithms with
sound state representations through encapsulation of manifolds*, 2013.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, TypeVar

import numpy as np

from ..core.belief import Belief, ManifoldGaussian
from ..core.history import DataProvider
from ..core.manifold import Manifold
from ..core.time import TimeProto

__all__ = ["UKFModel", "ManifoldUKF"]

Tm = TypeVar("Tm", bound=TimeProto)


def _to_float(t) -> float:
    if hasattr(t, "mu"):
        return float(t.mu)
    return float(t)


@dataclass
class UKFModel:
    """
    Description of a system for the UKF. Same shape as
    :class:`EKFModel <codynamic_sensor_data.estimation.ekf.EKFModel>`
    minus the Jacobians.
    """

    manifold: Manifold
    f: Callable[[Any, Any, float], Any]
    h: Callable[[Any], np.ndarray]
    Q_fn: Callable[[float], np.ndarray]
    R: np.ndarray
    obs_dim: int
    # Unscented parameters --- defaults are the standard ones.
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0
    # Iteration controls for the Fréchet mean of propagated sigma points.
    fr_mean_iters: int = 10
    fr_mean_tol: float = 1e-9


class ManifoldUKF(Generic[Tm]):
    """
    Unscented Kalman filter on a manifold.

    Implements the :class:`Estimator
    <codynamic_sensor_data.core.simulator.Estimator>` protocol with
    :class:`ManifoldGaussian` beliefs.
    """

    def __init__(self, model: UKFModel) -> None:
        self.model = model

    # --- core operations ------------------------------------------------

    def predict(self, belief: Belief, dt, u) -> ManifoldGaussian:
        if not isinstance(belief, ManifoldGaussian):
            raise TypeError(
                f"ManifoldUKF requires ManifoldGaussian, got {type(belief).__name__}"
            )
        dt_f = _to_float(dt)
        sigmas, w_m, w_c = self._sigmas(belief)
        # Propagate.
        propagated = [self.model.f(s, u, dt_f) for s in sigmas]
        x_pred = self._frechet_mean(propagated, w_m, belief.manifold, sigmas[0])
        # Tangent-space covariance about x_pred.
        n = belief.dim
        P = np.zeros((n, n))
        for i, s in enumerate(propagated):
            v = belief.manifold.log(x_pred, s)
            P = P + w_c[i] * np.outer(v, v)
        P = P + self.model.Q_fn(dt_f)
        P = 0.5 * (P + P.T)
        return belief.with_mean(x_pred).with_cov(P)

    def update(self, belief: Belief, obs: np.ndarray, t) -> ManifoldGaussian:
        if not isinstance(belief, ManifoldGaussian):
            raise TypeError(
                f"ManifoldUKF requires ManifoldGaussian, got {type(belief).__name__}"
            )
        sigmas, w_m, w_c = self._sigmas(belief)
        # Observation through each sigma point.
        zetas = np.stack([np.asarray(self.model.h(s)) for s in sigmas])
        z_mean = np.sum(np.asarray(w_m)[:, None] * zetas, axis=0)
        # Innovation covariance.
        n = belief.dim
        p = self.model.obs_dim
        P_zz = np.zeros((p, p))
        P_xz = np.zeros((n, p))
        for i, (s, z) in enumerate(zip(sigmas, zetas)):
            dz = z - z_mean
            P_zz = P_zz + w_c[i] * np.outer(dz, dz)
            v = belief.manifold.log(belief.mean_point, s)
            P_xz = P_xz + w_c[i] * np.outer(v, dz)
        P_zz = P_zz + self.model.R
        K = P_xz @ np.linalg.inv(P_zz)
        delta = K @ (np.asarray(obs) - z_mean)
        x_post = belief.manifold.exp(belief.mean_point, delta)
        P_post = belief.cov - K @ P_zz @ K.T
        P_post = 0.5 * (P_post + P_post.T)
        return belief.with_mean(x_post).with_cov(P_post)

    def smooth(
        self,
        observations: DataProvider,
        controls: DataProvider,
        t_query,
        prior: Belief,
    ) -> ManifoldGaussian:
        """Forward UKF only (no manifold-aware backward pass in v0)."""
        if not isinstance(prior, ManifoldGaussian):
            raise TypeError("prior must be a ManifoldGaussian")

        events = self._merge_events(observations, controls)
        if not events:
            return prior

        t_query_f = _to_float(t_query)
        belief: ManifoldGaussian = prior
        u_current = None
        t_prev = _to_float(events[0][0])
        last_t = t_prev
        for (t_evt, kind, payload) in events:
            t_evt_f = _to_float(t_evt)
            dt = t_evt_f - t_prev
            if t_evt_f > t_query_f and last_t <= t_query_f:
                # Roll only up to t_query, not past it.
                dt_query = t_query_f - last_t
                if dt_query > 0:
                    belief = self.predict(belief, dt_query, u_current)
                return belief
            if dt > 0:
                belief = self.predict(belief, dt, u_current)
            if kind == "obs":
                belief = self.update(belief, payload, t_evt)
            else:
                u_current = payload
            t_prev = t_evt_f
            last_t = t_evt_f

        if t_query_f > last_t:
            dt = t_query_f - last_t
            return self.predict(belief, dt, u_current)
        return belief

    # --- internals ------------------------------------------------------

    def _sigmas(self, belief: ManifoldGaussian):
        n = belief.dim
        lam = (self.model.alpha**2) * (n + self.model.kappa) - n
        # Symmetric square root via Cholesky (covariance assumed PSD).
        try:
            L = np.linalg.cholesky((n + lam) * belief.cov)
        except np.linalg.LinAlgError:
            # Fall back to symmetric eigenroot if cholesky fails.
            w, V = np.linalg.eigh((n + lam) * belief.cov)
            w = np.clip(w, 0.0, None)
            L = V @ np.diag(np.sqrt(w))
        # Sigma points: 2n+1 of them. Index 0 is the mean.
        cols = [L[:, i] for i in range(n)]
        sigmas = [belief.mean_point]
        for c in cols:
            sigmas.append(belief.manifold.exp(belief.mean_point, c))
        for c in cols:
            sigmas.append(belief.manifold.exp(belief.mean_point, -c))
        # Weights (van der Merwe scaled UT).
        w_m = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)))
        w_c = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)))
        w_m[0] = lam / (n + lam)
        w_c[0] = lam / (n + lam) + (1.0 - self.model.alpha**2 + self.model.beta)
        return sigmas, w_m, w_c

    def _frechet_mean(
        self,
        points: list,
        weights,
        manifold: Manifold,
        seed,
    ):
        """Iterated Karcher / Fréchet mean of manifold points.

        Stops when the weighted tangent residual norm falls below
        ``fr_mean_tol`` or after ``fr_mean_iters`` iterations.
        """
        x = seed
        for _ in range(self.model.fr_mean_iters):
            v_bar = np.zeros(manifold.dim())
            for w, p in zip(weights, points):
                v_bar = v_bar + w * manifold.log(x, p)
            x = manifold.exp(x, v_bar)
            if float(np.linalg.norm(v_bar)) < self.model.fr_mean_tol:
                break
        return x

    @staticmethod
    def _merge_events(observations: DataProvider, controls: DataProvider):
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
        merged.sort(
            key=lambda e: (_to_float(e[0]), 0 if e[1] == "ctrl" else 1)
        )
        return merged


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
