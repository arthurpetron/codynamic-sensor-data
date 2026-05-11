"""
codynamic_sensor_data.quickstart.simple
========================================

Opinionated defaults for "I just want IMU-to-arm style smoothing".

The :func:`quickstart_pipeline` factory builds a fully-wired
:class:`CodynamicSimulator` with a linear-Gaussian estimator,
zero-mean Gaussian prior, and Euclidean state space. Suitable for any
problem where state and observation are vectors, dynamics are roughly
``x_dot = A x + B u`` with isotropic process noise, and you want
rewindable smoothing without writing protocol glue.

Drop down to the protocols when you outgrow this --- the simple case
should never become a ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.belief import GaussianBelief
from ..core.simulator import CodynamicSimulator
from ..core.time import FloatTime
from ..estimation.optimal_control import (
    LinearGaussianEstimator,
    LinearGaussianModel,
)

__all__ = ["QuickstartPipeline", "quickstart_pipeline"]


@dataclass
class QuickstartPipeline:
    """
    Convenience wrapper around a :class:`CodynamicSimulator` with the
    quickstart defaults wired in.

    Use :meth:`ingest` to log a sensor sample, :meth:`state_at` to
    query the smoothed belief, and :meth:`actuate` to record a control
    input that was applied.
    """

    sim: CodynamicSimulator

    def ingest(self, t: float, observation: np.ndarray) -> None:
        self.sim.ingest(FloatTime(t), observation)

    def state_at(self, t: float) -> GaussianBelief:
        return self.sim.state_at(FloatTime(t))  # type: ignore[return-value]

    def actuate(self, t: float, u: np.ndarray) -> None:
        """Record a control input that was actually applied at ``t``.

        Per the optimal-control framing, ``u`` is evidence about the
        system input and is never revised."""
        self.sim.record_control(FloatTime(t), u)


def quickstart_pipeline(
    state_dim: int,
    obs_dim: int,
    *,
    process_noise: float = 0.01,
    measurement_noise: float = 0.05,
    initial_uncertainty: float = 1.0,
    A: np.ndarray | None = None,
    H: np.ndarray | None = None,
    B: np.ndarray | None = None,
) -> QuickstartPipeline:
    """
    Build a quickstart pipeline.

    Parameters
    ----------
    state_dim
        Dimension :math:`n` of the state vector.
    obs_dim
        Dimension :math:`p` of the observation vector.
    process_noise
        Scalar process-noise spectral density. ``Q_c = process_noise * I``.
    measurement_noise
        Scalar measurement-noise variance. ``R = measurement_noise * I``.
    initial_uncertainty
        Scalar prior covariance. ``P_0 = initial_uncertainty * I``.
    A
        Optional dynamics matrix. Defaults to zero (random walk).
    H
        Optional observation matrix. Defaults to identity if
        ``state_dim == obs_dim``, otherwise the first ``obs_dim`` rows
        of the identity.
    B
        Optional control-input matrix. ``None`` (default) means no
        control coupling --- pass an ``(n, m)`` matrix to enable.
    """
    if A is None:
        A = np.zeros((state_dim, state_dim))
    if H is None:
        if state_dim == obs_dim:
            H = np.eye(state_dim)
        else:
            H = np.eye(obs_dim, state_dim)
    Q_c = process_noise * np.eye(state_dim)
    R = measurement_noise * np.eye(obs_dim)
    model = LinearGaussianModel(A=A, B=B, H=H, Q_c=Q_c, R=R)
    estimator = LinearGaussianEstimator(model)
    prior = GaussianBelief.zero(state_dim, scale=initial_uncertainty)
    sim = CodynamicSimulator(estimator=estimator, prior=prior)
    return QuickstartPipeline(sim=sim)
