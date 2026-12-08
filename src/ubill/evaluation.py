"""Measuring the revenue protection screen against the injected tampering.

Three measures, answering three different questions.

Whether the screen is any good at all is the confusion matrix, and on a book
where one account in twenty has been interfered with it is the least useful of
the three.

Whether the inspection programme pays is precision at *k*: a team can visit a
fixed number of premises a month, and what matters is how many of those visits
find something. An inspection that finds nothing costs a morning; one that
finds a bypass recovers a year of unbilled consumption.

Whether the screen can be improved is the breakdown by tampering kind and, more
usefully, by how long the interference has been running. Detection is a
function of evidence, and an account tampered with two months before the screen
has supplied almost none. Reporting recall without that breakdown makes a
limitation of the data look like a limitation of the method.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

import numpy as np
import pandas as pd

from .generator import UtilityDataset
from .history import ConsumptionPanel
from .revenue import InspectionQueue, Investigation, RevenueProtectionEngine

DEFAULT_THRESHOLDS = tuple(Decimal(str(round(0.05 * i, 2))) for i in range(1, 19))

DEFAULT_CAPACITIES = (5, 10, 20, 40, 80)


@dataclass(frozen=True, slots=True)
class ScreenResult:
    """Counts at one threshold, and what follows from them."""

    threshold: Decimal
    caught: int
    false_alarms: int
    missed: int
    correctly_passed: int

    @property
    def flagged(self) -> int:
        return self.caught + self.false_alarms

    @property
    def tampered(self) -> int:
        return self.caught + self.missed

    @property
    def accounts(self) -> int:
        return self.flagged + self.missed + self.correctly_passed

    @property
    def precision(self) -> float:
        return self.caught / self.flagged if self.flagged else 0.0

    @property
    def recall(self) -> float:
        return self.caught / self.tampered if self.tampered else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def inspection_rate(self) -> float:
        """Share of the book that would be visited."""
        return self.flagged / self.accounts if self.accounts else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "threshold": float(self.threshold),
            "flagged": self.flagged,
            "caught": self.caught,
            "false_alarms": self.false_alarms,
            "missed": self.missed,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "inspection_rate": self.inspection_rate,
        }

    def __str__(self) -> str:
        return (f"threshold {self.threshold}: {self.caught} found, "
                f"{self.false_alarms} wasted visits, {self.missed} missed "
                f"(precision {self.precision:.1%}, recall {self.recall:.1%})")


class ProtectionEvaluator:
    """Scores a screen against the dataset that produced it."""

    def __init__(self, dataset: UtilityDataset) -> None:
        if not dataset.events:
            raise ValueError("no injected tampering to evaluate against")
        self.dataset = dataset

    @property
    def tampered(self) -> set[str]:
        return self.dataset.tampered_accounts

    def base_rate(self, panel: ConsumptionPanel) -> float:
        screened = {h.account_no for h in panel}
        return len(self.tampered & screened) / max(len(screened), 1)

    # ----- fixed threshold ---------------------------------------------
    def assess(self, queue: InspectionQueue, panel: ConsumptionPanel,
               threshold: Decimal | str | float | None = None) -> ScreenResult:
        cut = Decimal(str(threshold)) if threshold is not None else Decimal(0)
        flagged = {i.account_no for i in queue if i.score >= cut}
        screened = {h.account_no for h in panel}
        tampered = self.tampered & screened
        caught = flagged & tampered
        return ScreenResult(
            threshold=cut,
            caught=len(caught),
            false_alarms=len(flagged - tampered),
            missed=len(tampered - flagged),
            correctly_passed=len(screened - flagged - tampered),
        )

    def sweep(self, queue: InspectionQueue, panel: ConsumptionPanel,
              thresholds: Sequence[Decimal] | None = None) -> pd.DataFrame:
        return pd.DataFrame([
            self.assess(queue, panel, t).as_dict()
            for t in (thresholds or DEFAULT_THRESHOLDS)
        ])

    def best_threshold(self, queue: InspectionQueue,
                       panel: ConsumptionPanel) -> ScreenResult:
        candidates = [self.assess(queue, panel, t) for t in DEFAULT_THRESHOLDS]
        return max(candidates, key=lambda r: (r.f1, r.recall))

    # ----- the inspection programme ------------------------------------
    def precision_at(self, queue: InspectionQueue, visits: int,
                     by_value: bool = True) -> float:
        """Hit rate for a team that can make ``visits`` inspections."""
        if visits < 1:
            raise ValueError("a programme makes at least one visit")
        ordered = queue.investigations if by_value else queue.by_score()
        selected = ordered[:visits]
        if not selected:
            return 0.0
        found = sum(1 for i in selected if i.account_no in self.tampered)
        return found / len(selected)

    def recall_at(self, queue: InspectionQueue, visits: int,
                  by_value: bool = True) -> float:
        if not self.tampered:
            return 0.0
        ordered = queue.investigations if by_value else queue.by_score()
        found = sum(1 for i in ordered[:visits] if i.account_no in self.tampered)
        return found / len(self.tampered)

    def programme_table(self, queue: InspectionQueue, panel: ConsumptionPanel,
                        capacities: Sequence[int] = DEFAULT_CAPACITIES
                        ) -> pd.DataFrame:
        """What a month of inspections returns at each team capacity.

        Reported twice over, because the two orderings serve different ends:
        ranking by score finds the most tampering, ranking by value at risk
        recovers the most revenue, and they are not the same list.
        """
        base = self.base_rate(panel)
        rows = []
        for visits in capacities:
            if visits > len(queue) and rows:
                break
            by_score = self.precision_at(queue, visits, by_value=False)
            by_value = self.precision_at(queue, visits, by_value=True)
            recovered = sum(
                float(i.revenue_at_risk.amount)
                for i in queue.investigations[:visits]
                if i.account_no in self.tampered)
            rows.append({
                "visits": visits,
                "precision_by_score": by_score,
                "precision_by_value": by_value,
                "recall": self.recall_at(queue, visits),
                "lift": by_score / base if base else 0.0,
                "revenue_identified": recovered,
            })
        return pd.DataFrame(rows)

    # ----- diagnostics --------------------------------------------------
    def by_kind(self, queue: InspectionQueue) -> pd.DataFrame:
        """Recall per tampering pattern, with how much of the load was hidden."""
        flagged = {i.account_no for i in queue}
        rows: dict[str, dict[str, float]] = {}
        for account, event in self.dataset.events.items():
            row = rows.setdefault(event.kind.value, {
                "kind": event.kind.value, "injected": 0, "found": 0,
                "share_registered": 0.0})
            row["injected"] += 1
            row["share_registered"] += event.share_registered
            if account in flagged:
                row["found"] += 1
        frame = pd.DataFrame(rows.values())
        if frame.empty:
            return frame
        frame["share_registered"] = frame["share_registered"] / frame["injected"]
        frame["recall"] = frame["found"] / frame["injected"]
        return frame.sort_values("recall").reset_index(drop=True)

    def by_evidence(self, queue: InspectionQueue, bands: Sequence[int] = (3, 6, 12)
                    ) -> pd.DataFrame:
        """Recall against how long the interference has been running.

        The most informative measure in this module. Detection is a function
        of evidence, and an account interfered with two periods before the
        screen has supplied almost none; counting it as a miss without saying
        so turns a property of the data into an apparent failure of method.
        """
        flagged = {i.account_no for i in queue}
        periods = len(self.dataset.periods)
        edges = list(bands) + [periods + 1]
        labels = []
        for i, edge in enumerate(edges):
            low = 0 if i == 0 else edges[i - 1]
            labels.append(f"{low + 1}-{edge}" if edge <= periods else f"{low + 1}+")

        rows = {label: {"elapsed_periods": label, "injected": 0, "found": 0}
                for label in labels}
        for account, event in self.dataset.events.items():
            elapsed = periods - event.began_in
            for label, edge in zip(labels, edges):
                low = 0 if labels.index(label) == 0 else edges[labels.index(label) - 1]
                if low < elapsed <= edge:
                    rows[label]["injected"] += 1
                    if account in flagged:
                        rows[label]["found"] += 1
                    break
        frame = pd.DataFrame([r for r in rows.values() if r["injected"] > 0])
        if frame.empty:
            return frame
        frame["recall"] = frame["found"] / frame["injected"]
        return frame.reset_index(drop=True)

    def by_detector(self, engine: RevenueProtectionEngine,
                    panel: ConsumptionPanel) -> pd.DataFrame:
        """Per-detector precision: when this test fires, how often is it right.

        The number that decides whether a detector is worth its weight. One
        firing constantly at the base rate is contributing noise however
        sound its reasoning.
        """
        fired: dict[str, dict[str, float]] = {}
        for history in panel:
            tampered = history.account_no in self.tampered
            for finding in engine.examine(history, panel):
                row = fired.setdefault(finding.code, {
                    "fired": 0, "true": 0, "score": 0.0})
                row["fired"] += 1
                row["score"] += float(finding.score)
                if tampered:
                    row["true"] += 1
        if not fired:
            return pd.DataFrame(columns=["detector", "fired", "true_positives",
                                         "precision", "mean_score", "lift"])
        base = self.base_rate(panel)
        rows = []
        for code, row in fired.items():
            precision = row["true"] / row["fired"]
            rows.append({
                "detector": code,
                "fired": int(row["fired"]),
                "true_positives": int(row["true"]),
                "precision": precision,
                "mean_score": row["score"] / row["fired"],
                "lift": precision / base if base else 0.0,
            })
        return (pd.DataFrame(rows).sort_values("precision", ascending=False)
                .reset_index(drop=True))

    def onset_accuracy(self, queue: InspectionQueue) -> pd.DataFrame:
        """How close the level detector's dating is to when tampering began.

        A back-bill needs a date, not just a finding. The sustained-drop
        detector names the period it believes the level changed, and that
        claim is checkable against the injected truth.
        """
        rows = []
        for investigation in queue:
            event = self.dataset.events.get(investigation.account_no)
            if event is None:
                continue
            finding = next((f for f in investigation.findings
                            if f.code == "SUSTAINED_DROP"), None)
            if finding is None or "began_index" not in finding.evidence:
                continue
            estimated = int(finding.evidence["began_index"])
            rows.append({
                "account_no": investigation.account_no,
                "kind": event.kind.value,
                "true_period": event.began_in,
                "estimated_period": estimated,
                "error_periods": estimated - event.began_in,
            })
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frame["absolute_error"] = frame["error_periods"].abs()
        return frame

    def missed(self, queue: InspectionQueue) -> pd.DataFrame:
        """The tampered accounts the screen did not raise, and why they are hard."""
        flagged = {i.account_no for i in queue}
        periods = len(self.dataset.periods)
        rows = []
        for account, event in self.dataset.events.items():
            if account in flagged:
                continue
            rows.append({
                "account_no": account,
                "kind": event.kind.value,
                "began_in": event.began_in,
                "elapsed_periods": periods - event.began_in,
                "share_registered": event.share_registered,
            })
        return pd.DataFrame(rows).sort_values("elapsed_periods") \
            if rows else pd.DataFrame()

    def report(self, queue: InspectionQueue, panel: ConsumptionPanel,
               threshold: Decimal | str | float = "0.30") -> str:
        result = self.assess(queue, panel, threshold)
        best = self.best_threshold(queue, panel)
        return "\n".join([
            f"accounts screened        {len(panel):,}",
            f"tampered                 {len(self.tampered & {h.account_no for h in panel})}"
            f" ({self.base_rate(panel):.2%} of the book)",
            f"at threshold {result.threshold}       {result}",
            f"best F1 threshold        {best}",
            f"precision in 10 visits   {self.precision_at(queue, 10, by_value=False):.0%}",
            f"revenue identified       UGX "
            f"{sum(float(i.revenue_at_risk.amount) for i in queue if i.account_no in self.tampered):,.0f}",
        ])

    def __repr__(self) -> str:
        return f"ProtectionEvaluator({len(self.dataset.events)} injected events)"
