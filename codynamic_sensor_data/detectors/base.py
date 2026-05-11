# Superseded by ``protocol.py``.
#
# An earlier draft defined the ``Detector`` protocol here. The canonical
# location is now ``codynamic_sensor_data.detectors.protocol``; the
# package's ``__init__.py`` imports from there. This file is retained
# only to avoid a breaking removal in case any out-of-tree code imports
# ``codynamic_sensor_data.detectors.base``.

from .protocol import Detector  # noqa: F401
