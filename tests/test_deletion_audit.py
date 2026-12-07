"""Matched-deletion checks exercise the same estimator and rewind paths as ingest."""

from operator import eq

import numpy as np
import pytest

from codynamic_sensor_data import FloatTime, quickstart_pipeline
from codynamic_sensor_data.fusion.deletion_audit import (
    SensorObservation,
    audit_observation_orders,
)


def simulator():
    sim = quickstart_pipeline(1, 1, B=np.ones((1, 1))).sim
    sim.record_control(FloatTime(0), np.array([1.0]))
    return sim


EVENTS = {
    "a": SensorObservation(FloatTime(1), np.array([1.5]), "encoder"),
    "b": SensorObservation(FloatTime(2), np.array([1.0]), "encoder"),
    "c": SensorObservation(FloatTime(0), np.array([0.0]), "reference"),
}
FIRST = ("a", "b", "c")
SECOND = ("b", "a", "c")


def rewind_source(sim):
    return sim.rewinds[-1].sensor_id if sim.rewinds else None


def test_mask_witness_hides_behind_intact_readout():
    audit = audit_observation_orders(
        EVENTS, FIRST, SECOND, make_simulator=simulator, readout=rewind_source, agree=eq,
    )
    assert audit.masks_checked == 4
    assert audit.witness.retained == {"a", "b"}
    assert (audit.witness.first, audit.witness.second) == (None, "encoder")


def test_same_orders_agree_for_smoothed_mean_and_covariance_on_every_mask():
    def readout(sim):
        belief = sim.state_at(FloatTime(2))
        return np.array([belief.mu.item(), belief.cov.item()])

    audit = audit_observation_orders(
        EVENTS, FIRST, SECOND, make_simulator=simulator, readout=readout,
        agree=lambda a, b: bool(np.allclose(a, b, rtol=0.0, atol=1e-12)),
    )
    assert audit.witness is None
    assert audit.masks_checked == 8


def test_admissible_masks_require_reference_when_two_encoder_events_are_kept():
    audit = audit_observation_orders(
        EVENTS, FIRST, SECOND, make_simulator=simulator, readout=rewind_source, agree=eq,
        admissible=lambda kept: not {"a", "b"} <= kept or "c" in kept,
    )
    assert audit.witness is None
    assert audit.masks_checked == 7


def test_empty_mask_keeps_applied_control_and_fixed_observation():
    def boundary():
        sim = simulator()
        sim.ingest(FloatTime(0), np.array([0.0]), sensor_id="fixed")
        return sim

    def readout(sim):
        assert len(sim.controls) == 1
        assert len(sim.observations) == 1
        return sim.state_at(FloatTime(3)).mean().item()

    def check_boundary(first, second):
        assert first == pytest.approx(3.0)
        assert second == pytest.approx(3.0)
        return first == second

    audit = audit_observation_orders(
        {}, (), (), make_simulator=boundary, readout=readout, agree=check_boundary,
    )
    assert audit.masks_checked == 1 and audit.witness is None


def test_occurrences_with_same_sensor_and_timestamp_remain_distinct():
    events = {
        "first": SensorObservation(FloatTime(1), 11, "encoder"),
        "second": SensorObservation(FloatTime(1), 22, "encoder"),
    }
    def history(sim):
        return tuple(v.value for v in sim.observations.history(FloatTime(1), FloatTime(1)))

    result = audit_observation_orders(
        events, tuple(events), tuple(reversed(events)), make_simulator=simulator,
        readout=history, agree=eq,
    )
    assert result.witness.retained == {"first", "second"}
    assert (result.witness.first, result.witness.second) == ((22, 11), (11, 22))


@pytest.mark.parametrize(("order", "limit", "error"), [
    (("a", "b"), 8, "exactly once"),
    (("a", "a", "c"), 8, "exactly once"),
    (("a", "b", "z"), 8, "exactly once"),
    (FIRST, 7, "max_masks"),
    (FIRST, 0, "max_masks"),
])
def test_invalid_order_or_limit_fails_before_factory_runs(order, limit, error):
    def unexpected_factory():
        pytest.fail("Invalid audit began replay")

    with pytest.raises(ValueError, match=error):
        audit_observation_orders(
            EVENTS, FIRST, order, make_simulator=unexpected_factory,
            readout=rewind_source, agree=eq, max_masks=limit,
        )


def test_empty_admissible_family_and_shared_factory_are_rejected():
    sim = simulator()
    with pytest.raises(ValueError, match="No admissible"):
        audit_observation_orders(
            EVENTS, FIRST, SECOND, make_simulator=lambda: sim, readout=rewind_source,
            agree=eq, admissible=lambda mask: False,
        )
    with pytest.raises(ValueError, match="fresh simulator"):
        audit_observation_orders(
            EVENTS, FIRST, SECOND, make_simulator=lambda: sim, readout=rewind_source, agree=eq,
        )
    assert len(sim.observations) == 0
