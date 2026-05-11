"""
Scalar smoothing example
========================

A toy 1-D process to exercise the quickstart pipeline end-to-end:

* True state: :math:`x(t) = \\sin(t)`.
* Observations: :math:`y(t) = x(t) + v(t)`,
  :math:`v \\sim \\mathcal{N}(0, 0.05^2)`.
* Model: random walk (``A = 0``) with measurement matrix ``H = [1]``.

We feed observations in *out of order* to demonstrate that smoothing
gives the same answer as in-order ingestion --- the rewindability
guarantee in action.

Run with::

    python examples/scalar_smoothing.py
"""

from __future__ import annotations

import numpy as np

from codynamic_sensor_data import quickstart_pipeline


def main() -> None:
    rng = np.random.default_rng(42)
    times = np.linspace(0.0, 10.0, 200)
    truth = np.sin(times)
    obs = truth + 0.05 * rng.standard_normal(times.shape)

    # Two pipelines: one ingests in order, one ingests in reverse.
    in_order = quickstart_pipeline(state_dim=1, obs_dim=1)
    reversed_order = quickstart_pipeline(state_dim=1, obs_dim=1)

    for t, y in zip(times, obs):
        in_order.ingest(t, np.array([y]))
    for t, y in reversed(list(zip(times, obs))):
        reversed_order.ingest(t, np.array([y]))

    # Query both at a representative middle time.
    t_q = 5.0
    truth_q = np.sin(t_q)
    in_order_est = in_order.state_at(t_q).mean()[0]
    reversed_est = reversed_order.state_at(t_q).mean()[0]

    print(f"truth       : {truth_q: .5f}")
    print(f"in-order est: {in_order_est: .5f}")
    print(f"reversed est: {reversed_est: .5f}")
    print(f"|in - rev|  : {abs(in_order_est - reversed_est): .2e}")
    print(
        "(should be tiny --- ingestion order does not affect the "
        "smoothed estimate)"
    )


if __name__ == "__main__":
    main()
