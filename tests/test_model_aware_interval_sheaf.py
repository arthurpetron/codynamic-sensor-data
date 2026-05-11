"""Tests for model-aware interval gluing."""

from __future__ import annotations

import numpy as np
import pytest

from codynamic_sensor_data import (
    GluingFailure,
    Interval,
    IntervalSheaf,
    ModelAwareIntervalSheaf,
    ModeledSection,
    SampledSection,
    SensorModel,
)


def _section(ts: list[float], ys: list[float]) -> SampledSection:
    return SampledSection(ts=np.asarray(ts), ys=np.asarray(ys))


def test_model_transform_allows_sensors_to_glue_in_common_frame() -> None:
    raw = IntervalSheaf(tol=1e-6)
    a = _section([0.0, 1.0], [0.0, 1.0])
    b = _section([0.0, 1.0], [10.0, 11.0])
    with pytest.raises(GluingFailure):
        raw.glue({Interval(0.0, 1.0): a, Interval(0.0, 1.1): b})

    modeled = ModelAwareIntervalSheaf(
        {
            "base": SensorModel("base", lambda t, y: np.asarray(y)),
            "offset": SensorModel("offset", lambda t, y: np.asarray(y) - 10.0),
        },
        tol=1e-6,
    )
    ma = ModeledSection("base", a)
    mb = ModeledSection("offset", b)

    glued = modeled.glue({Interval(0.0, 1.0): ma, Interval(0.0, 1.1): mb})

    assert glued.sensor_id == "common"
    assert np.allclose(glued.section.ts, np.array([0.0, 1.0]))
    assert np.allclose(glued.section.ys, np.array([0.0, 1.0]))


def test_model_aware_agreement_requires_comparable_overlap() -> None:
    modeled = ModelAwareIntervalSheaf(
        {
            "a": SensorModel("a", lambda t, y: np.asarray(y)),
            "b": SensorModel("b", lambda t, y: np.asarray(y)),
        },
        sample_match_tol=0.0,
    )
    a = ModeledSection("a", _section([0.0], [0.0]))
    b = ModeledSection("b", _section([1.0], [1.0]))

    assert not modeled.agree(a, b, Interval(0.0, 1.0))
    with pytest.raises(GluingFailure):
        modeled.glue({Interval(0.0, 1.0): a, Interval(0.0, 1.1): b})


def test_dynamics_propagator_can_make_shifted_samples_comparable() -> None:
    def propagate(value, t_from, t_to, sensor_from, sensor_to):
        velocity = 1.0
        return np.asarray(value) + velocity * (t_to - t_from)

    modeled = ModelAwareIntervalSheaf(
        {
            "a": SensorModel("a", lambda t, y: np.asarray(y)),
            "b": SensorModel("b", lambda t, y: np.asarray(y)),
        },
        sample_match_tol=0.0,
        propagate=propagate,
    )
    a = ModeledSection("a", _section([0.0], [0.0]))
    b = ModeledSection("b", _section([1.0], [1.0]))

    assert modeled.agree(a, b, Interval(0.0, 1.0))
