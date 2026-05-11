"""
codynamic_sensor_data.detectors
================================

Composable detectors that watch incoming sensor samples and emit
:class:`Surprisal
<codynamic_sensor_data.core.surprisal.Surprisal>` events when the
ground-truth assumption is forfeit.

Three regimes (matching the three :class:`SurprisalCause` enum
values):

* :class:`CadenceMonitor` --- ``UNRESPONSIVE``. Trips when a sensor
  goes silent for longer than its expected cadence allows.
* :class:`DiscontinuityDetector` --- ``DISCONTINUOUS``. Trips when a
  sample's rate of change relative to the previous sample exceeds a
  configured plausibility bound.
* (``MISALIGNED`` is structural --- emitted by :class:`Sheaf
  <codynamic_sensor_data.core.sheaf.Sheaf>` gluing failures, not by
  per-sample inspection.)

Detectors plug into :class:`CodynamicSimulator
<codynamic_sensor_data.core.simulator.CodynamicSimulator>` via the
``detectors`` constructor argument; the simulator runs each detector
on every ``ingest`` call and records non-``None`` returns into the
surprisal log.
"""

from .cadence_monitor import CadenceMonitor
from .discontinuity_detector import DiscontinuityDetector
from .protocol import Detector

__all__ = ["Detector", "CadenceMonitor", "DiscontinuityDetector"]
