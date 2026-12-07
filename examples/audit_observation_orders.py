"""Which observation deletion exposes a difference between two arrival orders?

Run after installing the package: python examples/audit_observation_orders.py
"""

from operator import eq

import numpy as np

from codynamic_sensor_data import FloatTime, quickstart_pipeline
from codynamic_sensor_data.fusion.deletion_audit import (
    SensorObservation,
    audit_observation_orders,
)


def simulator():
    # Each offline replay starts at the same prior with the same applied input.
    sim = quickstart_pipeline(1, 1, B=np.ones((1, 1))).sim
    sim.record_control(FloatTime(0.0), np.array([1.0]))
    return sim


def latest_rewind_source(sim):
    return sim.rewinds[-1].sensor_id if sim.rewinds else None


if __name__ == "__main__":
    events = {
        "encoder#1": SensorObservation(FloatTime(1.0), np.array([1.0]), "encoder"),
        "encoder#2": SensorObservation(FloatTime(2.0), np.array([2.0]), "encoder"),
        "reference#1": SensorObservation(FloatTime(0.0), np.array([0.0]), "reference"),
    }
    first = ("encoder#1", "encoder#2", "reference#1")
    second = ("encoder#2", "encoder#1", "reference#1")
    audit = audit_observation_orders(
        events, first, second, make_simulator=simulator,
        readout=latest_rewind_source, agree=eq,
    )
    # Both intact streams end with a reference-triggered rewind. Withholding
    # that occurrence exposes the earlier encoder rewind unique to order two.
    witness = audit.witness
    assert witness is not None
    print(f"Retained: {sorted(witness.retained)}")
    print(f"Latest rewind source: {witness.first!r} vs {witness.second!r}")
