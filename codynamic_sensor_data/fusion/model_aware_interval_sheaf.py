"""
codynamic_sensor_data.fusion.model_aware_interval_sheaf
=======================================================

Model-aware gluing for sampled time-series.

``IntervalSheaf`` compares two sections directly in their native
coordinates. That is correct only when both sensors measure the same
quantity in the same frame. Real systems usually need more structure:
calibration, frame transforms, latency compensation, and dynamics.

This module adds a small concrete layer for that case. A
``SensorModel`` maps each local sensor value into a shared comparison
space. An optional propagator carries a transformed value from its
sample time to another sample time before comparison. Agreement is
therefore "same object-history under the sensor/dynamics model," not
raw timestamp/value equality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from ..core.sheaf import GluingFailure
from .interval_sheaf import Interval, SampledSection

__all__ = [
    "SensorModel",
    "ModeledSection",
    "ModelAwareIntervalSheaf",
]


@dataclass(frozen=True)
class SensorModel:
    """
    How a sensor's local value becomes comparable to other sensors.

    ``to_common(t, y)`` maps a local observation at time ``t`` into a
    shared comparison space: for example, a robot-base pose, a world
    frame point, or a predicted observation manifold coordinate.
    """

    sensor_id: str
    to_common: Callable[[float, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ModeledSection:
    """A sampled section tagged with the sensor model that produced it."""

    sensor_id: str
    section: SampledSection


class ModelAwareIntervalSheaf:
    """
    Sheaf over time intervals with model-aware agreement.

    Parameters
    ----------
    models
        Sensor models keyed by ``sensor_id``.
    tol
        Sup-norm tolerance in shared comparison space.
    sample_match_tol
        Maximum timestamp separation considered comparable directly.
    propagate
        Optional function ``(value, t_from, t_to, sensor_from, sensor_to)
        -> value``. Use it to encode dynamics or latency compensation
        when sample grids are not exactly aligned.
    require_comparable_overlap
        If true, a non-empty time overlap with no comparable samples
        fails agreement instead of being treated as vacuous success.
    """

    def __init__(
        self,
        models: Mapping[str, SensorModel],
        *,
        tol: float = 1e-3,
        sample_match_tol: float = 0.0,
        propagate: Callable[
            [np.ndarray, float, float, str, str], np.ndarray
        ] | None = None,
        require_comparable_overlap: bool = True,
    ) -> None:
        self.models = dict(models)
        self.tol = float(tol)
        self.sample_match_tol = float(sample_match_tol)
        self.propagate = propagate
        self.require_comparable_overlap = bool(require_comparable_overlap)

    def restrict(
        self,
        section: ModeledSection,
        sub_region: Interval,
    ) -> ModeledSection:
        sec = section.section
        if sub_region.is_empty():
            restricted = SampledSection(
                ts=np.empty(0),
                ys=np.empty((0,) + sec.ys.shape[1:]),
            )
        else:
            mask = (sec.ts >= sub_region.lo) & (sec.ts <= sub_region.hi)
            restricted = SampledSection(ts=sec.ts[mask], ys=sec.ys[mask])
        return ModeledSection(sensor_id=section.sensor_id, section=restricted)

    def agree(
        self,
        s1: ModeledSection,
        s2: ModeledSection,
        overlap: Interval,
    ) -> bool:
        if overlap.is_empty():
            return True
        r1 = self.restrict(s1, overlap).section
        r2 = self.restrict(s2, overlap).section
        if len(r1.ts) == 0 or len(r2.ts) == 0:
            return not self.require_comparable_overlap

        compared = False
        for t1, y1 in zip(r1.ts, r1.ys):
            j = self._closest_index(r2.ts, float(t1))
            if j < 0:
                continue
            t2 = float(r2.ts[j])
            if abs(t2 - float(t1)) > self.sample_match_tol and self.propagate is None:
                continue
            c1 = self._to_common(s1.sensor_id, float(t1), y1)
            c2 = self._to_common(s2.sensor_id, t2, r2.ys[j])
            if self.propagate is not None:
                c2 = self.propagate(c2, t2, float(t1), s2.sensor_id, s1.sensor_id)
            elif abs(t2 - float(t1)) > self.sample_match_tol:
                continue
            compared = True
            if np.max(np.abs(np.asarray(c1) - np.asarray(c2))) > self.tol:
                return False
        return compared or not self.require_comparable_overlap

    def glue(
        self,
        sections: Mapping[Interval, ModeledSection],
    ) -> ModeledSection:
        regions = list(sections.keys())
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                ov = regions[i].intersect(regions[j])
                if ov.is_empty():
                    continue
                s_i = sections[regions[i]]
                s_j = sections[regions[j]]
                if not self.agree(s_i, s_j, ov):
                    raise GluingFailure(
                        region_a=regions[i],
                        region_b=regions[j],
                        section_a=s_i,
                        section_b=s_j,
                        overlap=ov,
                    )

        all_ts: list[np.ndarray] = []
        all_ys: list[np.ndarray] = []
        for sec in sections.values():
            model = self.models[sec.sensor_id]
            all_ts.append(sec.section.ts)
            all_ys.append(
                np.asarray(
                    [
                        model.to_common(float(t), np.asarray(y))
                        for t, y in zip(sec.section.ts, sec.section.ys)
                    ]
                )
            )
        ts = np.concatenate(all_ts) if all_ts else np.empty(0)
        ys = np.concatenate(all_ys) if all_ys else np.empty(0)
        if ts.size == 0:
            return ModeledSection(
                sensor_id="common",
                section=SampledSection(ts=ts, ys=ys),
            )
        order = np.argsort(ts, kind="stable")
        ts = ts[order]
        ys = ys[order]
        out_ts: list[float] = []
        out_ys: list[np.ndarray] = []
        i = 0
        n = len(ts)
        while i < n:
            j = i
            while j + 1 < n and (ts[j + 1] - ts[i]) <= self.sample_match_tol:
                j += 1
            out_ts.append(float(ts[i]))
            out_ys.append(np.mean(ys[i : j + 1], axis=0))
            i = j + 1
        return ModeledSection(
            sensor_id="common",
            section=SampledSection(ts=np.asarray(out_ts), ys=np.asarray(out_ys)),
        )

    def _to_common(self, sensor_id: str, t: float, y: np.ndarray) -> np.ndarray:
        try:
            model = self.models[sensor_id]
        except KeyError as exc:
            raise KeyError(f"missing SensorModel for {sensor_id!r}") from exc
        return np.asarray(model.to_common(t, np.asarray(y)))

    @staticmethod
    def _closest_index(ts: np.ndarray, t: float) -> int:
        if len(ts) == 0:
            return -1
        return int(np.argmin(np.abs(ts - t)))
