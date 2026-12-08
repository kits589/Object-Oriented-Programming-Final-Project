"""The anomaly detector contract.

Non-technical loss — meter tampering, bypass, illegal connection — does not
have one signature. A bypassed meter shows a sustained drop; a slowed register
shows a gradual one; a dead meter shows zeros; a connection taken from a
neighbour's supply shows a drop on one account and a rise on another. No
single test finds all of them, which is why this is a family of detectors
behind one contract rather than one cleverer detector.

Every detector returns a score in [0, 1] and, more importantly, a reason. An
inspection queue that cannot tell a field team *why* an account is on it
produces visits that find nothing and a team that stops believing the list.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Any, ClassVar, Mapping

from ..errors import InsufficientHistory
from ..history import ConsumptionHistory, ConsumptionPanel

ZERO = Decimal(0)
ONE = Decimal(1)


@dataclass(frozen=True, slots=True)
class DetectorScore:
    """One detector's finding about one account."""

    code: str
    account_no: str
    score: Decimal
    reason: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not ZERO <= self.score <= ONE:
            raise ValueError(
                f"{self.code}: score {self.score} is outside [0, 1]")
        object.__setattr__(self, "evidence", dict(self.evidence))

    @property
    def view(self) -> Mapping[str, Any]:
        """The evidence, read-only."""
        return MappingProxyType(self.evidence)

    def __str__(self) -> str:
        return f"[{self.code} {self.score:.2f}] {self.reason}"


class AnomalyDetector(ABC):
    """Base class for every detector.

    :meth:`score` is a template method. It refuses accounts with too little
    history before the subclass sees them, so no detector has to repeat that
    check, and none can accidentally pronounce on an account with two readings.
    """

    code: ClassVar[str] = ""
    name: ClassVar[str] = ""
    needs_periods: ClassVar[int] = 6

    def __init__(self, weight: Decimal | str = "1.0") -> None:
        if not self.code:
            raise ValueError(f"{type(self).__name__} must declare a code")
        self.weight = Decimal(str(weight))
        if self.weight <= 0:
            raise ValueError(f"{self.code}: weight must be positive")

    def score(self, history: ConsumptionHistory,
              panel: ConsumptionPanel | None = None) -> DetectorScore | None:
        if len(history) < self.needs_periods:
            raise InsufficientHistory(self.needs_periods, len(history),
                                      history.account_no)
        return self._score(history, panel)

    def score_or_none(self, history: ConsumptionHistory,
                      panel: ConsumptionPanel | None = None) -> DetectorScore | None:
        """Score, treating too little history as "nothing to say"."""
        try:
            return self.score(history, panel)
        except InsufficientHistory:
            return None

    @abstractmethod
    def _score(self, history: ConsumptionHistory,
               panel: ConsumptionPanel | None) -> DetectorScore | None:
        """Return a finding if the pattern is present, otherwise ``None``."""

    def finding(self, history: ConsumptionHistory, score: Decimal,
                reason: str, **evidence: Any) -> DetectorScore:
        return DetectorScore(self.code, history.account_no,
                             min(ONE, max(ZERO, score)), reason, evidence)

    def settings(self) -> dict[str, Any]:
        return {"weight": str(self.weight),
                "needs_periods": self.needs_periods}

    def __str__(self) -> str:
        return f"{self.code} - {self.name}"

    def __repr__(self) -> str:
        settings = ", ".join(f"{k}={v}" for k, v in self.settings().items())
        return f"{type(self).__name__}({settings})"


def confidence_from(value: Decimal | float, quiet: Decimal | float,
                    certain: Decimal | float) -> Decimal:
    """Map a measurement onto a score in [0, 1].

    At or below ``quiet`` the detector has nothing to say; at ``certain`` it
    is as sure as it can be. Scaling between them is what makes the
    inspection queue a ranking rather than an unordered set of accounts that
    happened to cross a line.
    """
    value = Decimal(str(value))
    quiet = Decimal(str(quiet))
    certain = Decimal(str(certain))
    if quiet == certain:
        raise ValueError("quiet and certain must differ")
    if certain > quiet:
        if value <= quiet:
            return ZERO
        return min(ONE, (value - quiet) / (certain - quiet))
    if value >= quiet:
        return ZERO
    return min(ONE, (quiet - value) / (quiet - certain))
