"""
codynamic_sensor_data.core.time
================================

Time abstractions for codynamic simulators.

Time is treated as a *type slot* rather than a fixed scalar, because the
duronic framing of codynamic systems requires that timestamps themselves
may carry uncertainty: the "extended now" is not a point on the real line
but a localized region of temporal support.

Concrete defaults
-----------------

- :class:`FloatTime` --- thin wrapper around ``float``, no uncertainty.
- :class:`UncertainTime` --- :math:`t \\sim \\mathcal{N}(\\mu, \\sigma^2)`,
  for regimes where the clock itself is noisy. Use
  :meth:`UncertainTime.from_access_time` when the timestamp is a host
  access / receipt time and the physical observation likely happened
  before it.

Any type satisfying :class:`TimeProto` works as ``Tm``. The library never
assumes ``Tm == float``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = [
    "TimeProto",
    "FloatTime",
    "UncertainTime",
]


@runtime_checkable
class TimeProto(Protocol):
    """
    Protocol for time values.

    A time type must support ordering, addition, and subtraction. By
    convention :math:`t_1 - t_0` yields a "duration" of the same type.
    Uncertainty in time, if present, is encoded inside the type.
    """

    def __lt__(self, other: "TimeProto") -> bool: ...
    def __le__(self, other: "TimeProto") -> bool: ...
    def __add__(self, other: "TimeProto") -> "TimeProto": ...
    def __sub__(self, other: "TimeProto") -> "TimeProto": ...


@dataclass(frozen=True, order=True)
class FloatTime:
    """
    Default concrete time: a single real value, no uncertainty.

    Examples
    --------
    >>> a, b = FloatTime(1.0), FloatTime(2.5)
    >>> (b - a).t
    1.5
    >>> a < b
    True
    """

    t: float

    def __add__(self, other: "FloatTime") -> "FloatTime":  # type: ignore[override]
        return FloatTime(self.t + other.t)

    def __sub__(self, other: "FloatTime") -> "FloatTime":
        return FloatTime(self.t - other.t)

    def __float__(self) -> float:
        return float(self.t)


@dataclass(frozen=True)
class UncertainTime:
    """
    Time with Gaussian uncertainty: :math:`t \\sim \\mathcal{N}(\\mu, \\sigma^2)`.

    Used in regimes where timestamps themselves are noisy --- clock skew
    between sensor and host, software-estimated transport latency, or
    duronic logic where causal "now" is intrinsically extended.

    Notes
    -----
    Ordering is *conservative*: ``a < b`` iff the upper one-sigma of
    ``a`` lies strictly below the lower one-sigma of ``b``. This is
    deliberately strict --- two times whose support overlaps are treated
    as incomparable from the viewpoint of strict order, while ``__le__``
    falls back to comparing means.

    Subtraction and addition assume independence and combine variances:
    :math:`(a \\pm b) \\sim \\mathcal{N}(\\mu_a \\pm \\mu_b,
    \\sigma_a^2 + \\sigma_b^2)`.
    """

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be non-negative, got {self.sigma}")

    def __lt__(self, other: "UncertainTime") -> bool:
        return (self.mu + self.sigma) < (other.mu - other.sigma)

    def __le__(self, other: "UncertainTime") -> bool:
        return self.mu <= other.mu

    def __add__(self, other: "UncertainTime") -> "UncertainTime":
        return UncertainTime(
            self.mu + other.mu,
            (self.sigma**2 + other.sigma**2) ** 0.5,
        )

    def __sub__(self, other: "UncertainTime") -> "UncertainTime":
        return UncertainTime(
            self.mu - other.mu,
            (self.sigma**2 + other.sigma**2) ** 0.5,
        )

    @classmethod
    def from_access_time(
        cls,
        access_t: float,
        *,
        sigma: float,
        previous_t: float | None = None,
        next_t: float | None = None,
        latency_bias: float = 1.0,
        cover_k: float = 1.0,
    ) -> "UncertainTime":
        """
        Infer physical observation time from a reported access timestamp.

        Access / receipt time is usually an upper bound-ish proxy for
        observation time: the world was observed, the sensor / driver /
        host did some work, and only then did software attach the
        timestamp. This constructor encodes that asymmetry by placing
        the Gaussian mean before ``access_t``.

        ``previous_t`` and ``next_t`` optionally provide the temporal
        bracket from neighboring observations. The returned
        ``cover_k``-sigma interval is fitted inside that bracket and
        never above ``access_t``. This is still represented as a
        Gaussian operating point for compatibility with estimators, but
        its construction remembers the causal direction of access time.
        """
        if sigma < 0.0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")
        if cover_k <= 0.0:
            raise ValueError(f"cover_k must be positive, got {cover_k}")
        if latency_bias < 0.0:
            raise ValueError(
                f"latency_bias must be non-negative, got {latency_bias}"
            )
        lo = float("-inf") if previous_t is None else float(previous_t)
        hi = min(float(access_t), float("inf") if next_t is None else float(next_t))
        if lo > hi:
            raise ValueError(
                f"temporal bracket is empty: previous_t={previous_t}, "
                f"access_t={access_t}, next_t={next_t}"
            )

        sigma_eff = float(sigma)
        if sigma_eff > 0.0 and lo != float("-inf"):
            sigma_eff = min(sigma_eff, max((hi - lo) / (2.0 * cover_k), 0.0))
        preferred_mu = float(access_t) - latency_bias * sigma_eff
        if sigma_eff == 0.0:
            mu = min(max(preferred_mu, lo), hi)
            return cls(mu=mu, sigma=0.0)

        mu_lo = lo + cover_k * sigma_eff if lo != float("-inf") else float("-inf")
        mu_hi = hi - cover_k * sigma_eff
        if mu_lo > mu_hi:
            mid = 0.5 * (lo + hi)
            return cls(mu=mid, sigma=max((hi - lo) / (2.0 * cover_k), 0.0))
        mu = min(max(preferred_mu, mu_lo), mu_hi)
        return cls(mu=mu, sigma=sigma_eff)

    def overlaps(self, other: "UncertainTime", k: float = 1.0) -> bool:
        """
        Test whether two uncertain times have overlapping ``k``-sigma support.

        Useful when deciding whether two events are "causally simultaneous"
        in the duronic sense --- their temporal support cannot be
        distinguished at confidence level ``k``.
        """
        lo_self = self.mu - k * self.sigma
        hi_self = self.mu + k * self.sigma
        lo_other = other.mu - k * other.sigma
        hi_other = other.mu + k * other.sigma
        return not (hi_self < lo_other or hi_other < lo_self)

    def support(self, k: float = 1.0) -> tuple[float, float]:
        """Return the finite ``k``-sigma interval used as a cover."""
        if k < 0.0:
            raise ValueError(f"k must be non-negative, got {k}")
        return (self.mu - k * self.sigma, self.mu + k * self.sigma)
