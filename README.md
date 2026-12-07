# codynamic-sensor-data

**A type-polymorphic, sheaf-theoretic library for causally consistent sensor fusion and state estimation.**

This is the generic substrate underneath
[codynamic_head_imu_to_UR5e_sim](https://github.com/arthurpetron/codynamic_head_imu_to_UR5e_sim).
It exposes the rewindable, causally-consistent simulation protocol as a small set of
typed primitives that any sensor → estimator → actuator pipeline can compose against.

If you want a 30-line "IMU → arm" application, jump to
[Quickstart](#quickstart). If you want to know why the architecture is shaped this
way, read on.

---

## What this is for

You have:

- **One or more sensors** producing time-stamped data, possibly at different rates,
  with latency, jitter, drift, and the occasional dropout.
- **A state** you want to track — possibly on a manifold (orientation, pose, …),
  possibly with non-Gaussian uncertainty.
- **One or more actuators** consuming control signals at their own cadence.
- **A feedback loop** between them.

You want a pipeline that:

1. **Accepts data whenever it arrives**, without insisting on a hardware-level sync.
2. **Lets you query state at any past or present time**, refining its answer as more
   evidence arrives.
3. **Keeps actuator history causal**, so known controls constrain what the object
   could physically have done.
4. **Treats sensors as ground truth by default**, but flags surprisal when sensors
   disagree, go silent, or imply impossible jumps.
5. **Represents late observations as rewind events**, including how much they pull
   the former present belief.
6. **Reports realtime lead/lag**, so an application can show whether the represented
   state is behind realtime, realtime, or predicted ahead.
7. **Keeps the math correct under composition** — if you stack two sensors, two
   estimators, or two simulators, you should get a thing whose semantics you can
   still reason about.
8. **Doesn't lock you into one data type, one estimator, or one notion of time.**

That's what this library provides.

---

## Architectural commitments

### 1. Optimal control as the estimator framing

The simulator is a feedback system in standard state-space form:

$$\dot{x} = f(x, u, t) + w(t), \qquad y = h(x, t) + v(t)$$

The estimator is a Luenberger-style observer with optimal gain — Kalman-Bucy in
continuous time, Kalman in discrete time, Rauch–Tung–Striebel smoother for
rewindable queries. The package includes linear-Gaussian, EKF, and UKF
implementations; particle filters and factor graphs can plug in through the same
`Estimator` protocol.

This framing gives us a clean answer to "what happens when a
rewind contradicts a past action?" — **nothing**. Past control inputs $u(t)$ are
part of the causal record, not predictions to be revised. The smoother reconciles
known inputs with new evidence about outputs into one belief trajectory. Controls
are never clamped, penalized, or rewritten after the fact.

Late observations are different from arrival-order discontinuities. If a sample
arrives with a timestamp earlier than the latest observation, the simulator records
a `RewindEvent`: the belief at the former present before the late sample, the
belief after recomputing with the late sample, and a `RewindBudget` summarizing
the size of the present-time pull. Small coherent late samples get a light budget;
large discrepancies get heavier reconciliation hints. The default budgeter is
deliberately simple and replaceable.

### 2. Sheaf gluing for sensor fusion

Sensors are ground truth. Each sensor produces a **local section** of a sheaf $F$
over the simulator's domain (region of space-time, of state space, or of some
product). The simulator's job is to **glue** these sections into a global section.

Formally:

- A presheaf $F$ assigns to each region $U$ a set of sections $F(U)$ and gives a
  restriction map $F(U) \to F(V)$ for $V \subseteq U$.
- A sheaf adds the **gluing axiom**: given an open cover $\{U_i\}$ of $U$ and
  sections $s_i \in F(U_i)$ that agree on every overlap $U_i \cap U_j$, there is
  a unique global section $s \in F(U)$ restricting to each $s_i$.

In code: `Sheaf.restrict`, `Sheaf.agree`, `Sheaf.glue`, with a `GluingFailure`
exception when sections disagree on overlap.

The simplest concrete sheaf, `IntervalSheaf`, compares sampled values directly.
For real sensors that live in different frames or have known calibration offsets,
use `ModelAwareIntervalSheaf`: each `SensorModel` maps local sensor values into a
common comparison space, and an optional propagator can compare shifted samples
through a dynamics or latency model.

### 3. Surprisal: when ground truth is forfeit

The ground-truth sensor assumption is forfeit in exactly three regimes:

- **Unresponsive** — sensor stops producing data within its expected cadence.
- **Misaligned** — sections fail to agree on overlap (gluing failure).
- **Discontinuous** — data exhibits non-physical jumps relative to its own past.

Each trips a `Surprisal` event with structured cause. *Detection* is decoupled
from *policy* — what to do with a suspect sensor is your call, not the library's.

### 4. Time as a type slot

Time is `Tm`, a type parameter. Default `FloatTime` is a wrapper over `float`.
`UncertainTime` carries a Gaussian over an instant for regimes where the clock
itself is noisy (the duronic "extended now"). For sensor receipt timestamps,
`UncertainTime.from_access_time(...)` biases the physical observation time before
the host access time and fits the finite Gaussian cover inside neighboring
temporal observations when those are known.

The separate `RealtimeLag` type reports the signed offset between the represented
state time and wall-clock time. It renders as labels such as `-0.051s`,
`realtime`, or `+0.052s`, and exposes `dial_value()` for analog displays centered
at realtime.

### 5. Genericity at the type level

The simulator is `CodynamicSimulator[Tm, S, X, A]` — generic in time,
sensor-space, state-space, and actuation-space. Estimators, manifolds, sheaves,
and beliefs each carry their own type parameters. The library is data-type
agnostic; numpy arrays, dataclasses, JAX pytrees, ROS messages all work as long
as they satisfy the relevant protocol.

---

## Architecture map

```
codynamic_sensor_data/
├── core/
│   ├── time.py         # Tm: TimeProto, FloatTime, UncertainTime
│   ├── manifold.py     # X on a manifold: exp / log / dim
│   ├── belief.py       # Belief[X]: Delta, GaussianBelief
│   ├── history.py      # Stamped, DataProvider, History (rewindable)
│   ├── sheaf.py        # Region, Presheaf, Sheaf, GluingFailure
│   ├── realtime.py     # RealtimeLag, realtime_lag
│   ├── surprisal.py    # Surprisal, SurprisalCause, SurprisalLog
│   └── simulator.py    # CodynamicSimulator[Tm, S, X, A]
├── estimation/
│   ├── optimal_control.py   # Kalman + RTS smoother (linear-Gaussian)
│   ├── ekf.py               # Manifold-aware EKF + RTS smoother
│   └── ukf.py               # Manifold-aware UKF
├── detectors/
│   ├── cadence_monitor.py
│   └── discontinuity_detector.py
├── fusion/
│   ├── interval_sheaf.py
│   ├── model_aware_interval_sheaf.py
│   └── manifold_section_sheaf.py
└── quickstart/
    └── simple.py            # IMU-to-arm style helpers
```

Each layer has one job:

- **core/** — *what* a codynamic system is. Types and protocols only, no algorithms.
- **estimation/** — algorithmic primitives. The optimal-control reference
  implementation lives here; EKF and UKF are included for manifold-valued state.
- **fusion/** — concrete sheaves. The reference one is over closed time intervals
  with a tolerance-based agreement relation; model-aware and manifold-valued
  variants cover calibrated sensors and SO(3)/SE(3)-style values.
- **detectors/** — cadence and discontinuity monitors that emit structured
  surprisal events.
- **quickstart/** — opinionated defaults so the simple case is ~30 lines.

---

## Install

From a checkout:

```bash
python -m pip install -e .
python -m pip install -e ".[test]"
pytest
```

Runtime dependency is intentionally small: `numpy`. The test extra installs
`pytest` and `hypothesis`.

---

## Quickstart

```python
import numpy as np
from codynamic_sensor_data import quickstart_pipeline

# A toy: a 1-D process with one noisy sensor and one applied control.
sensor_stream = [(t, np.sin(t) + 0.05 * np.random.randn()) for t in np.linspace(0, 10, 200)]

pipeline = quickstart_pipeline(
    state_dim=1,
    obs_dim=1,
    process_noise=0.01,
    measurement_noise=0.05,
)

for t, y in sensor_stream:
    pipeline.ingest(t, np.array([y]))
    estimate = pipeline.state_at(t).mean()
    pipeline.actuate(t, estimate)         # control law: u = x_hat
```

For a fuller example with a head-IMU-to-arm style pipeline, see
`examples/head_imu_to_arm.py`.

### Late data: rewind, pull, and budget

```python
import numpy as np
from codynamic_sensor_data import (
    CodynamicSimulator,
    FloatTime,
    GaussianBelief,
    LinearGaussianEstimator,
    LinearGaussianModel,
    RewindEffort,
)

model = LinearGaussianModel(
    A=np.array([[0.0]]),
    B=np.array([[1.0]]),       # x_dot = u
    H=np.array([[1.0]]),
    Q_c=1e-6 * np.eye(1),
    R=1e-2 * np.eye(1),
)
sim = CodynamicSimulator(
    estimator=LinearGaussianEstimator(model),
    prior=GaussianBelief.zero(1),
)

sim.record_control(FloatTime(0.0), np.array([1.0]))
sim.ingest(FloatTime(0.0), np.array([0.0]), sensor_id="encoder")
sim.ingest(FloatTime(10.0), np.array([10.0]), sensor_id="encoder")

# Arrives late, but is coherent with x_dot = 1.
sim.ingest(FloatTime(5.0), np.array([5.0]), sensor_id="encoder")

event = sim.rewinds[-1]
assert event.budget.effort is RewindEffort.LIGHT
print(event.evidence["present_pull"])
```

Arrival-order detectors are skipped for late samples by default. The late sample
is handled by the rewind path instead of being mistaken for a temporal jump.

### Auditing observation arrival order

Two arrival orders can produce the same final readout and still disagree after
one observation is withheld. For short logs, `audit_observation_orders` replays
matched subsets of named observations on fresh simulators with the same prior
and applied controls. It returns a smallest-deletion witness with both readouts
when they differ. The [runnable example](examples/audit_observation_orders.py)
shows how deleting a reference sample exposes an encoder-triggered rewind.
The audit uses exhaustive replay of Nathan K's
[matched-deletion criterion](https://github.com/59thProfile/Deletion-Equivalence-of-Histories/blob/0c7764aa0126aad82c8bad8452041c9667d37b0e/paper/paper.tex#L187-L211).

### Realtime indicator

```python
from codynamic_sensor_data import FloatTime, realtime_lag

print(realtime_lag(FloatTime(9.949), FloatTime(10.0)).label)   # -0.051s
print(realtime_lag(FloatTime(10.002), FloatTime(10.0)).label)  # realtime
print(realtime_lag(FloatTime(10.052), FloatTime(10.0)).label)  # +0.052s

dial = realtime_lag(FloatTime(10.052), FloatTime(10.0)).dial_value(span=0.1)
```

Negative means the represented state is behind wall-clock time. Positive means
the system is predicting ahead.

### Access-time uncertainty

```python
from codynamic_sensor_data import UncertainTime

observed_t = UncertainTime.from_access_time(
    access_t=10.0,
    sigma=0.25,
    previous_t=9.6,
    next_t=10.4,
)

print(observed_t.mu)       # biased before access_t
print(observed_t.support())
```

Use this when a sensor timestamp is really a host access / receipt time. The
physical observation usually happened before the access timestamp, and the
neighboring observations bound the plausible temporal cover.

### Model-aware gluing

```python
import numpy as np
from codynamic_sensor_data import (
    Interval,
    ModelAwareIntervalSheaf,
    ModeledSection,
    SampledSection,
    SensorModel,
)

sheaf = ModelAwareIntervalSheaf(
    {
        "base_encoder": SensorModel("base_encoder", lambda t, y: y),
        "offset_encoder": SensorModel("offset_encoder", lambda t, y: y - 10.0),
    },
    tol=1e-6,
)

base = ModeledSection(
    "base_encoder",
    SampledSection(ts=np.array([0.0, 1.0]), ys=np.array([0.0, 1.0])),
)
offset = ModeledSection(
    "offset_encoder",
    SampledSection(ts=np.array([0.0, 1.0]), ys=np.array([10.0, 11.0])),
)

glued = sheaf.glue({Interval(0.0, 1.0): base, Interval(0.0, 1.1): offset})
```

The two sensors disagree as raw arrays, but agree after applying the sensor
model into a common frame.

---

## Protocols (the surface that matters)

```python
# A point in time. Default: FloatTime.
class TimeProto(Protocol):
    def __lt__(self, other) -> bool: ...
    def __le__(self, other) -> bool: ...
    def __sub__(self, other) -> "TimeProto": ...
    def __add__(self, other) -> "TimeProto": ...

# Source of timestamped data.
class DataProvider(Protocol[Tm, S]):
    def history(self, t_lo: Tm, t_hi: Tm) -> Iterable[Stamped[Tm, S]]: ...
    def latest(self) -> Stamped[Tm, S] | None: ...

# Belief[X]: abstract uncertainty container.
class Belief(Protocol[X]):
    def mean(self) -> X: ...

# Manifold: lift between X and its tangent space.
class Manifold(Protocol[X, V]):
    def exp(self, base: X, tangent: V) -> X: ...
    def log(self, base: X, target: X) -> V: ...
    def dim(self) -> int: ...

# Sheaf: restrict / agree / glue.
class Sheaf(Protocol[R, T]):
    def restrict(self, section: T, sub_region: R) -> T: ...
    def agree(self, s1: T, s2: T, overlap: R) -> bool: ...
    def glue(self, sections: Mapping[R, T]) -> T: ...

# Estimator: optimal-control flavored.
class Estimator(Protocol[Tm, S, X, A]):
    def predict(self, belief: Belief[X], dt: Tm, u: A | None) -> Belief[X]: ...
    def update(self, belief: Belief[X], obs: S, t: Tm) -> Belief[X]: ...
    def smooth(self,
               observations: DataProvider[Tm, S],
               controls: DataProvider[Tm, A],
               t_query: Tm,
               prior: Belief[X]) -> Belief[X]: ...
```

---

## What we test

The test suite includes both algebraic laws and public usage patterns.

- **Manifold:** `log(exp(base, v)) ≈ v` and `exp(base, log(base, target)) ≈ target`.
- **Sheaf:** `restrict(restrict(s, V), W) == restrict(s, W)` for $W \subseteq V \subseteq U$;
  `agree` is symmetric and reflexive on overlaps; `glue` produces a global section
  whose restriction to each $U_i$ recovers $s_i$ when sections agree.
- **Belief:** `mean` is well-defined; `Delta(x).mean() == x`.
- **History:** ordered insert + range-query is consistent with linear scan.
- **Control history:** mid-interval state queries use the control active over that
  interval.
- **Rewind:** late but coherent samples create light-budget rewind events; large
  discrepancies create heavier ones.
- **Realtime:** signed lead/lag labels and dial values are stable.
- **Uncertain access time:** receipt timestamps bias physical observation time
  before access time and respect temporal brackets.
- **Canonical use patterns:** `tests/test_canonical_use_patterns.py` exercises
  the public API examples end to end.

---

## What's not in here yet

Deliberately. These are slot-in extensions, not core:

- **Particle / factor-graph estimators.** The `Estimator` protocol is the
  contract; linear-Gaussian, EKF, and UKF implementations are included.
- **Hardware drivers and ROS adapters.** Use whatever you've got; pipe values into
  `CodynamicSimulator.ingest` and controls into `record_control`.
- **A domain-specific compute controller.** `DefaultRewindBudgetPolicy` is a
  transparent placeholder. A robot deployment should replace it with a model-aware
  policy keyed to innovation, actuator risk, and available compute.

---

## License

MIT.

## Author

Arthur Petron — [darthur.space](https://darthur.space)
