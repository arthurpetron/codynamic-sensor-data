"""
codynamic-sensor-data
======================

Type-polymorphic, sheaf-theoretic library for causally consistent
sensor fusion and state estimation.
"""

from .core import (
    Belief,
    CodynamicSimulator,
    ControlInput,
    DataProvider,
    Delta,
    Estimator,
    EuclideanManifold,
    FloatTime,
    GaussianBelief,
    GluingFailure,
    History,
    Manifold,
    ManifoldGaussian,
    Presheaf,
    Region,
    RealtimeLag,
    RealtimeRelation,
    RewindBudget,
    RewindBudgetPolicy,
    RewindEffort,
    RewindEvent,
    SE3,
    SO3,
    Sheaf,
    Stamped,
    Surprisal,
    SurprisalCause,
    SurprisalLog,
    TimeProto,
    UncertainTime,
    DefaultRewindBudgetPolicy,
    realtime_lag,
    skew,
    vee,
)
from .estimation import (
    EKFModel,
    LinearGaussianEstimator,
    LinearGaussianModel,
    ManifoldEKF,
    ManifoldUKF,
    UKFModel,
)
from .fusion import (
    Interval,
    IntervalSheaf,
    ManifoldSectionSheaf,
    ModelAwareIntervalSheaf,
    ModeledSection,
    SampledSection,
    SensorModel,
    StampedManifoldSection,
)
from .quickstart import QuickstartPipeline, quickstart_pipeline
from .detectors import (
    CadenceMonitor,
    Detector,
    DiscontinuityDetector,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # core: time
    "TimeProto", "FloatTime", "UncertainTime",
    # core: manifold
    "Manifold", "EuclideanManifold", "SO3", "SE3", "skew", "vee",
    # core: belief
    "Belief", "Delta", "GaussianBelief", "ManifoldGaussian",
    # core: history
    "Stamped", "DataProvider", "History",
    # core: sheaf
    "Region", "Presheaf", "Sheaf", "GluingFailure",
    # core: surprisal
    "SurprisalCause", "Surprisal", "SurprisalLog",
    # core: realtime
    "RealtimeRelation", "RealtimeLag", "realtime_lag",
    # core: simulator
    "ControlInput", "Estimator",
    "RewindEffort", "RewindBudget", "RewindBudgetPolicy",
    "DefaultRewindBudgetPolicy", "RewindEvent", "CodynamicSimulator",
    # estimation
    "LinearGaussianEstimator", "LinearGaussianModel",
    "ManifoldEKF", "EKFModel",
    "ManifoldUKF", "UKFModel",
    # fusion
    "Interval", "IntervalSheaf", "SampledSection",
    "SensorModel", "ModeledSection", "ModelAwareIntervalSheaf",
    "ManifoldSectionSheaf", "StampedManifoldSection",
    # quickstart
    "QuickstartPipeline", "quickstart_pipeline",
    # detectors
    "Detector", "CadenceMonitor", "DiscontinuityDetector",
]
