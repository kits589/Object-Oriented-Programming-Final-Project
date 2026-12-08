"""Turning detector scores into a list of premises worth visiting.

An inspection costs a vehicle, two people and most of a morning. The output
of this module is therefore not a set of flagged accounts but an ordered one,
and the order is by expected recovery rather than by suspicion: an account
that is probably bypassed but used forty units a month is worth less than one
that is possibly bypassed and used four thousand.

That is the difference between a model that is right and a programme that
pays for itself, and it is why :class:`Investigation` carries an estimate of
the revenue at stake alongside the score.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Iterator, Sequence

import pandas as pd

from .detectors.base import AnomalyDetector, DetectorScore
from .errors import InsufficientHistory
from .history import ConsumptionHistory, ConsumptionPanel
from .money import Money, Rate, total
from .tariffs import TariffBook, standard_book
from .units import Quantity, Unit

ZERO = Decimal(0)
ONE = Decimal(1)

#: Weighted score at which the combined signal saturates. Set so that one
#: detector at full confidence clears a working threshold on its own — a
#: bypass that only the level test can see is still a bypass — while two
#: moderate findings together outrank it.
SATURATION = Decimal("1.6")


@dataclass(frozen=True)
class Investigation:
    """One account recommended for inspection, and why."""

    account_no: str
    name: str
    customer_class: str
    feeder: str
    score: Decimal
    findings: tuple[DetectorScore, ...]
    monthly_shortfall: Quantity
    revenue_at_risk: Money
    raised_at: datetime = field(default_factory=datetime.now)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(f.code for f in self.findings)

    @property
    def reasons(self) -> str:
        return "; ".join(f.reason for f in self.findings)

    @property
    def agreement(self) -> int:
        """How many independent tests flagged this account.

        Reported because it is what a supervisor reads first: one detector
        can be wrong about an account in a way that three rarely are.
        """
        return len(self.findings)

    def __str__(self) -> str:
        return (f"{self.account_no} {self.name} score {self.score:.3f} "
                f"({', '.join(self.codes)}) risk {self.revenue_at_risk}")


class InspectionQueue:
    """The ordered list of premises to visit, with the views a team needs."""

    def __init__(self, investigations: Sequence[Investigation] = ()) -> None:
        self._items = sorted(investigations,
                             key=lambda i: (-i.revenue_at_risk.amount, -i.score))

    @property
    def investigations(self) -> tuple[Investigation, ...]:
        return tuple(self._items)

    def by_score(self) -> list[Investigation]:
        """Ordered by suspicion rather than by value."""
        return sorted(self._items, key=lambda i: -i.score)

    def top(self, count: int) -> list[Investigation]:
        return self._items[:count]

    def for_feeder(self, feeder: str) -> list[Investigation]:
        """A day's work for one team, since a feeder is a geography."""
        return [i for i in self._items if i.feeder == feeder]

    def get(self, account_no: str) -> Investigation | None:
        for item in self._items:
            if item.account_no == account_no:
                return item
        return None

    @property
    def total_at_risk(self) -> Money:
        return total(i.revenue_at_risk for i in self._items)

    def detector_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self._items:
            for code in item.codes:
                counts[code] = counts.get(code, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def agreement_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for item in self._items:
            counts[item.agreement] = counts.get(item.agreement, 0) + 1
        return dict(sorted(counts.items()))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "account_no": i.account_no,
                "name": i.name,
                "class": i.customer_class,
                "feeder": i.feeder,
                "score": float(i.score),
                "detectors": i.agreement,
                "codes": ",".join(i.codes),
                "shortfall_units": float(i.monthly_shortfall.value),
                "revenue_at_risk": float(i.revenue_at_risk.amount),
                "reasons": i.reasons,
            }
            for i in self._items
        ])

    def summary(self) -> str:
        return (f"{len(self._items)} accounts recommended for inspection, "
                f"{self.total_at_risk} of revenue at risk")

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Investigation]:
        return iter(self._items)


class RevenueProtectionEngine:
    """Runs every detector over every account and ranks what they find.

    Composes detectors rather than inheriting from any of them. The engine
    knows that detectors produce scores and reasons; it knows nothing about
    seasonal decomposition or clustering, and adding a detector that uses
    neither changes nothing here.
    """

    def __init__(self, detectors: Sequence[AnomalyDetector],
                 tariffs: TariffBook | None = None,
                 threshold: Decimal | str = "0.35",
                 saturation: Decimal = SATURATION) -> None:
        if not detectors:
            raise ValueError("an engine needs at least one detector")
        codes = [d.code for d in detectors]
        duplicates = {c for c in codes if codes.count(c) > 1}
        if duplicates:
            raise ValueError(f"duplicate detector codes: {sorted(duplicates)}")
        self.detectors = list(detectors)
        self.tariffs = tariffs or standard_book()
        self.threshold = Decimal(str(threshold))
        if not ZERO <= self.threshold <= ONE:
            raise ValueError("threshold must be in [0, 1]")
        self.saturation = saturation

    def examine(self, history: ConsumptionHistory,
                panel: ConsumptionPanel | None = None) -> list[DetectorScore]:
        """Every finding against one account, in detector order."""
        findings = []
        for detector in self.detectors:
            try:
                finding = detector.score(history, panel)
            except InsufficientHistory:
                continue
            if finding is not None and finding.score > 0:
                findings.append(finding)
        return findings

    def combine(self, findings: Sequence[DetectorScore]) -> Decimal:
        """Fuse findings into one score in [0, 1].

        Weighted sum then saturation, so that several moderate findings can
        together outrank one strong one — which is the right behaviour,
        because independent tests agreeing is stronger evidence than one test
        being confident.
        """
        gross = sum(
            (f.score * self._weight_of(f.code) for f in findings), ZERO)
        return min(ONE, gross / self.saturation)

    def _weight_of(self, code: str) -> Decimal:
        for detector in self.detectors:
            if detector.code == code:
                return detector.weight
        return ONE

    def _shortfall(self, history: ConsumptionHistory,
                   findings: Sequence[DetectorScore]) -> Quantity:
        """Units a month the account appears to have stopped registering.

        Taken from whichever finding quantified it, preferring the detectors
        that compare levels, because those are the ones that measured it.
        """
        latest = history.latest
        if latest is None:
            return Quantity.zero(history.unit)
        days = Decimal(latest.period.days)
        for code in ("SUSTAINED_DROP", "PEER_GROUP", "ZERO_CONSUMPTION",
                     "OWN_HISTORY"):
            finding = next((f for f in findings if f.code == code), None)
            if finding is None:
                continue
            evidence = finding.evidence
            if code == "SUSTAINED_DROP":
                gap = Decimal(str(evidence["before_daily"])) - \
                      Decimal(str(evidence["after_daily"]))
            elif code == "PEER_GROUP":
                gap = Decimal(str(evidence["peer_median_daily"])) - \
                      Decimal(str(evidence["own_daily"]))
            elif code == "ZERO_CONSUMPTION":
                gap = Decimal(str(evidence["previous_daily"]))
            else:
                gap = Decimal(str(evidence["median_daily"])) - \
                      Decimal(str(evidence["latest_daily"]))
            if gap > 0:
                return Quantity(gap * days, history.unit)
        return Quantity.zero(history.unit)

    def _value_of(self, history: ConsumptionHistory,
                  shortfall: Quantity) -> Money:
        """What those units would have been billed at, on this customer's tariff.

        An approximation, deliberately: it applies the tariff's own rate to
        the missing units and ignores the band the customer would have landed
        in. Precision here would be false, because the units were never
        measured in the first place.
        """
        if shortfall.is_zero():
            return Money.zero()
        tariff = self.tariffs.for_customer(history.customer)
        rate = (getattr(tariff, "energy_rate", None)
                or getattr(tariff, "vend_rate", None))
        if rate is None:
            schedule = getattr(tariff, "schedule", None)
            if schedule is None:
                return Money.zero()
            rate = schedule.bands[-1].rate
        return rate * shortfall

    def investigate(self, history: ConsumptionHistory,
                    panel: ConsumptionPanel | None = None) -> Investigation | None:
        """Examine one account, returning a recommendation if it warrants one."""
        findings = self.examine(history, panel)
        if not findings:
            return None
        score = self.combine(findings)
        if score < self.threshold:
            return None
        shortfall = self._shortfall(history, findings)
        return Investigation(
            account_no=history.account_no,
            name=history.customer.name,
            customer_class=history.customer_class.value,
            feeder=history.customer.feeder,
            score=score,
            findings=tuple(findings),
            monthly_shortfall=shortfall,
            revenue_at_risk=self._value_of(history, shortfall),
        )

    def screen(self, panel: ConsumptionPanel) -> InspectionQueue:
        """Run the whole book and return the inspection queue."""
        recommendations = []
        for history in panel:
            found = self.investigate(history, panel)
            if found is not None:
                recommendations.append(found)
        return InspectionQueue(recommendations)

    def describe(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "code": d.code,
                "detector": d.name,
                "weight": float(d.weight),
                "needs_periods": d.needs_periods,
                "settings": ", ".join(f"{k}={v}" for k, v in d.settings().items()
                                      if k not in ("weight", "needs_periods")),
            }
            for d in self.detectors
        ])

    def __len__(self) -> int:
        return len(self.detectors)

    def __repr__(self) -> str:
        return (f"RevenueProtectionEngine({len(self.detectors)} detectors, "
                f"threshold={self.threshold})")
