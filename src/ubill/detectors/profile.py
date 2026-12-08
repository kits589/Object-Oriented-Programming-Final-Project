"""Detectors that compare an account against its own past.

Three of the four tests in this module need nothing but one account's series,
which makes them cheap to run over a whole book and the first line of the
revenue protection screen.
"""
from __future__ import annotations

import statistics
from decimal import Decimal
from typing import Any

import numpy as np

from ..history import ConsumptionHistory, ConsumptionPanel
from .base import AnomalyDetector, DetectorScore, confidence_from

#: Scales a median absolute deviation to a standard-deviation equivalent.
MAD_SCALE = Decimal("0.6745")


class OwnHistoryDetector(AnomalyDetector):
    """Flags a drop in the latest period against the account's own baseline.

    A robust z-score rather than a standard one, because the thing being
    looked for is itself an outlier, and an outlier in the sample inflates
    the standard deviation enough to hide itself. The median absolute
    deviation does not move.

    Only falls are reported. A rise is an increase in revenue, and this half
    of the system exists to find revenue that has stopped arriving.
    """

    code = "OWN_HISTORY"
    name = "Deviation from the account's own baseline"
    needs_periods = 6

    def __init__(self, quiet_z: str = "2.0", certain_z: str = "6.0",
                 weight: Decimal | str = "1.0") -> None:
        super().__init__(weight)
        self.quiet_z = Decimal(quiet_z)
        self.certain_z = Decimal(certain_z)
        if self.certain_z <= self.quiet_z:
            raise ValueError("OWN_HISTORY: certain_z must exceed quiet_z")

    def _score(self, history: ConsumptionHistory,
               panel: ConsumptionPanel | None) -> DetectorScore | None:
        latest = history.latest
        median = history.median_daily(exclude_last=1)
        mad = history.mad_daily(exclude_last=1)
        if latest is None or median is None or mad is None:
            return None
        if median == 0:
            return None
        if mad == 0:
            # A perfectly steady account: any change at all is the signal.
            if latest.daily >= median:
                return None
            fall = (median - latest.daily) / median
            return self.finding(
                history, confidence_from(fall, "0.15", "0.60"),
                f"consumption fell from a perfectly steady "
                f"{median:,.1f} to {latest.daily:,.1f} per day",
                median_daily=float(median), latest_daily=float(latest.daily))

        z = MAD_SCALE * (latest.daily - median) / mad
        if z >= -self.quiet_z:
            return None
        drop = (median - latest.daily) / median
        return self.finding(
            history, confidence_from(-z, self.quiet_z, self.certain_z),
            f"latest period is {-z:.1f} robust deviations below this "
            f"account's median of {median:,.1f} per day, a fall of {drop:.0%}",
            z_score=float(z), median_daily=float(median),
            latest_daily=float(latest.daily), fall=float(drop))

    def settings(self) -> dict[str, Any]:
        return super().settings() | {"quiet_z": str(self.quiet_z),
                                     "certain_z": str(self.certain_z)}


class SustainedDropDetector(AnomalyDetector):
    """Finds the period a level shift began, and whether it has persisted since.

    The first version of this compared the last three periods against the six
    before them, and found almost nothing on generated data. The reason is
    worth recording, because it is a property of the problem and not of the
    code: a bypass fitted eighteen months ago is, by the time a fixed recent
    window is applied, simply what this account now looks like. There is no
    drop inside the window, because the drop happened before it.

    So the test is a changepoint scan instead. Every period that leaves
    enough history on both sides is tried as a split, the level before it is
    compared with the level from it to the present, and the split with the
    largest sustained fall is reported. Running to the present is what makes
    the fall "sustained": a dip that recovered has a small post-split fall
    because the recovery is inside that window.

    The period it picks is also an estimate of when the interference began,
    which is what a prosecution and a back-bill both need.
    """

    code = "SUSTAINED_DROP"
    name = "A persistent fall in level, dated"
    needs_periods = 8

    def __init__(self, recent: int = 3, baseline: int = 6,
                 quiet_fall: str = "0.25", certain_fall: str = "0.65",
                 weight: Decimal | str = "1.2") -> None:
        super().__init__(weight)
        if recent < 2:
            raise ValueError("SUSTAINED_DROP: a level needs at least two periods")
        if baseline < 2:
            raise ValueError("SUSTAINED_DROP: a baseline needs at least two periods")
        self.recent = recent
        self.baseline = baseline
        self.quiet_fall = Decimal(quiet_fall)
        self.certain_fall = Decimal(certain_fall)
        self.needs_periods = max(self.needs_periods, recent + baseline)

    def _best_split(self, daily: list[float]) -> tuple[int, float, float, float] | None:
        """The split point with the largest fall that holds to the present."""
        best: tuple[int, float, float, float] | None = None
        for split in range(self.baseline, len(daily) - self.recent + 1):
            before = daily[max(0, split - self.baseline):split]
            after = daily[split:]
            if not before or not after:
                continue
            mean_before = sum(before) / len(before)
            mean_after = sum(after) / len(after)
            if mean_before <= 0 or mean_after >= mean_before:
                continue
            fall = (mean_before - mean_after) / mean_before
            if best is None or fall > best[1]:
                best = (split, fall, mean_before, mean_after)
        return best

    def _score(self, history: ConsumptionHistory,
               panel: ConsumptionPanel | None) -> DetectorScore | None:
        daily = [float(v) for v in history.daily()]
        found = self._best_split(daily)
        if found is None:
            return None
        split, fall, before, after = found
        if Decimal(str(fall)) < self.quiet_fall:
            return None

        # A level that is steady at its new value reads as a changed
        # installation; one that is merely noisy reads as a quiet few months.
        tail = daily[split:]
        spread = statistics.pstdev(tail) if len(tail) > 1 else 0.0
        steadiness = 1.0 - min(1.0, spread / after) if after > 0 else 0.0
        score = confidence_from(fall, self.quiet_fall, self.certain_fall)
        score = min(Decimal(1), score * Decimal(str(0.75 + 0.25 * steadiness)))

        began = history.points[split].period if split < len(history) else None
        when = began.month_label if began is not None else f"period {split}"
        return self.finding(
            history, score,
            f"level fell {fall:.0%} from {when} and has held there for "
            f"{len(tail)} periods ({before:,.1f} to {after:,.1f} per day)",
            fall=float(fall), before_daily=float(before),
            after_daily=float(after), steadiness=round(steadiness, 3),
            began_index=split, periods_since=len(tail),
            began_label=began.month_label if began else None)

    def settings(self) -> dict[str, Any]:
        return super().settings() | {
            "recent": self.recent, "baseline": self.baseline,
            "quiet_fall": str(self.quiet_fall),
            "certain_fall": str(self.certain_fall)}


class ZeroConsumptionDetector(AnomalyDetector):
    """Flags an account that has stopped registering while still connected.

    The signature of a dead or disconnected meter on a live supply, and the
    simplest test here — but also the one most likely to be right, because an
    account that used three hundred units a month and now registers nothing
    has either moved out or stopped being measured.
    """

    code = "ZERO_CONSUMPTION"
    name = "Registering nothing on a live supply"
    needs_periods = 4

    def __init__(self, consecutive: int = 2, weight: Decimal | str = "1.3") -> None:
        super().__init__(weight)
        if consecutive < 1:
            raise ValueError("ZERO_CONSUMPTION: consecutive must be positive")
        self.consecutive = consecutive

    def _score(self, history: ConsumptionHistory,
               panel: ConsumptionPanel | None) -> DetectorScore | None:
        daily = history.daily()
        trailing = daily[-self.consecutive:]
        if len(trailing) < self.consecutive or any(v > 0 for v in trailing):
            return None
        earlier = [v for v in daily[:-self.consecutive] if v > 0]
        if not earlier:
            # Never registered anything: a new or unused connection, not a loss.
            return None
        previous = statistics.median(earlier)
        zeros = 0
        for value in reversed(daily):
            if value > 0:
                break
            zeros += 1
        return self.finding(
            history, confidence_from(zeros, self.consecutive - 1,
                                     self.consecutive + 3),
            f"nothing registered for {zeros} periods after a median of "
            f"{previous:,.1f} per day",
            zero_periods=zeros, previous_daily=float(previous))

    def settings(self) -> dict[str, Any]:
        return super().settings() | {"consecutive": self.consecutive}
