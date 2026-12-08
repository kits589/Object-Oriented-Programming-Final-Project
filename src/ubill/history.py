"""Consumption series, and the panel of them that peer comparison needs.

A detector asks one of two kinds of question. Most ask whether an account has
departed from its own past, which needs only that account's series. One asks
whether it has departed from accounts like it, which needs every account's
series and a definition of "like it".

:class:`ConsumptionHistory` serves the first and :class:`ConsumptionPanel` the
second, and both are passed to every detector so that the detector interface
stays uniform. A detector that does not need the panel simply ignores it,
which costs nothing and keeps the engine from having to know which kind of
question each detector asks.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

from .domain import BillingPeriod, Customer, CustomerClass
from .units import Quantity, Unit


@dataclass(frozen=True, slots=True)
class ConsumptionPoint:
    """One period's consumption for one account."""

    period: BillingPeriod
    quantity: Quantity

    @property
    def value(self) -> Decimal:
        return self.quantity.value

    @property
    def daily(self) -> Decimal:
        return self.quantity.value / self.period.days

    def __str__(self) -> str:
        return f"{self.period.month_label}: {self.quantity}"


class ConsumptionHistory:
    """An account's consumption, oldest period first.

    Comparisons are made on daily averages rather than period totals, because
    billing periods are not all the same length and a 28-day month is not
    evidence of a drop.
    """

    def __init__(self, customer: Customer,
                 points: Sequence[ConsumptionPoint] = ()) -> None:
        self.customer = customer
        self._points: list[ConsumptionPoint] = sorted(
            points, key=lambda p: p.period.end)

    def add(self, period: BillingPeriod, quantity: Quantity) -> None:
        self._points.append(ConsumptionPoint(period, quantity))
        self._points.sort(key=lambda p: p.period.end)

    @property
    def account_no(self) -> str:
        return self.customer.account_no

    @property
    def customer_class(self) -> CustomerClass:
        return self.customer.customer_class

    @property
    def points(self) -> tuple[ConsumptionPoint, ...]:
        return tuple(self._points)

    @property
    def latest(self) -> ConsumptionPoint | None:
        return self._points[-1] if self._points else None

    @property
    def unit(self) -> Unit:
        return self._points[0].quantity.unit if self._points else Unit.KWH

    def values(self) -> list[Decimal]:
        """Period totals, oldest first."""
        return [p.value for p in self._points]

    def daily(self) -> list[Decimal]:
        """Daily averages, oldest first. The comparable series."""
        return [p.daily for p in self._points]

    def series(self) -> pd.Series:
        """The daily series indexed by period end, for statistical work."""
        if not self._points:
            return pd.Series(dtype=float)
        return pd.Series(
            [float(p.daily) for p in self._points],
            index=pd.to_datetime([p.period.end for p in self._points]),
            name=self.account_no)

    def mean_daily(self, periods: int | None = None) -> Decimal | None:
        values = self.daily()
        if not values:
            return None
        window = values if periods is None else values[-periods:]
        return sum(window) / len(window)

    def median_daily(self, exclude_last: int = 0) -> Decimal | None:
        values = self.daily()
        if exclude_last:
            values = values[:-exclude_last]
        return statistics.median(values) if values else None

    def mad_daily(self, exclude_last: int = 0) -> Decimal | None:
        """Median absolute deviation, which outliers do not move."""
        values = self.daily()
        if exclude_last:
            values = values[:-exclude_last]
        if len(values) < 3:
            return None
        median = statistics.median(values)
        return statistics.median([abs(v - median) for v in values])

    def normalised(self) -> np.ndarray:
        """The daily series scaled to its own mean, for peer comparison.

        Scaling removes the size of the premises, which is not what peer
        comparison is asking about: a large factory and a small shop can have
        the same seasonal shape, and that shape is the comparable thing.
        """
        values = np.array([float(v) for v in self.daily()], dtype=float)
        if values.size == 0:
            return values
        mean = values.mean()
        return values / mean if mean > 0 else values

    def __len__(self) -> int:
        return len(self._points)

    def __iter__(self) -> Iterator[ConsumptionPoint]:
        return iter(self._points)

    def __repr__(self) -> str:
        return (f"ConsumptionHistory({self.account_no}, "
                f"{len(self._points)} periods)")


class ConsumptionPanel:
    """Every account's history, with the groupings peer comparison needs.

    Peer groups are formed within a customer class and a feeder, because
    comparing a domestic account against an industrial one says nothing, and
    two accounts on different feeders may differ for reasons of supply quality
    rather than of consumption.
    """

    def __init__(self, histories: Iterable[ConsumptionHistory] = ()) -> None:
        self._histories: dict[str, ConsumptionHistory] = {
            h.account_no: h for h in histories}

    def add(self, history: ConsumptionHistory) -> None:
        self._histories[history.account_no] = history

    def get(self, account_no: str) -> ConsumptionHistory:
        try:
            return self._histories[account_no]
        except KeyError:
            raise KeyError(f"no history for {account_no}") from None

    @property
    def histories(self) -> tuple[ConsumptionHistory, ...]:
        return tuple(self._histories.values())

    def of_class(self, customer_class: CustomerClass) -> list[ConsumptionHistory]:
        return [h for h in self._histories.values()
                if h.customer_class is customer_class]

    def cohort_of(self, history: ConsumptionHistory) -> list[ConsumptionHistory]:
        """Accounts comparable to this one: same class, same feeder.

        Falls back to the class alone where a feeder holds too few accounts
        for a comparison to mean anything.
        """
        same_feeder = [h for h in self._histories.values()
                       if h.customer_class is history.customer_class
                       and h.customer.feeder == history.customer.feeder
                       and h.account_no != history.account_no]
        if len(same_feeder) >= 8:
            return same_feeder
        return [h for h in self._histories.values()
                if h.customer_class is history.customer_class
                and h.account_no != history.account_no]

    def matrix(self, histories: Sequence[ConsumptionHistory],
               periods: int) -> tuple[np.ndarray, list[str]]:
        """Normalised series for a set of accounts, as a matrix.

        Only accounts with the full window are included; a short series
        padded to length would be compared against a shape it never had.
        """
        rows, accounts = [], []
        for history in histories:
            normalised = history.normalised()
            if normalised.size < periods:
                continue
            rows.append(normalised[-periods:])
            accounts.append(history.account_no)
        if not rows:
            return np.empty((0, periods)), []
        return np.vstack(rows), accounts

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for history in self._histories.values():
            latest = history.latest
            rows.append({
                "account_no": history.account_no,
                "name": history.customer.name,
                "class": history.customer_class.value,
                "feeder": history.customer.feeder,
                "periods": len(history),
                "latest_daily": None if latest is None else float(latest.daily),
                "median_daily": (None if history.median_daily() is None
                                 else float(history.median_daily())),
            })
        return pd.DataFrame(rows)

    def __len__(self) -> int:
        return len(self._histories)

    def __iter__(self) -> Iterator[ConsumptionHistory]:
        return iter(self._histories.values())

    def __contains__(self, account_no: object) -> bool:
        return account_no in self._histories

    def __repr__(self) -> str:
        return f"ConsumptionPanel({len(self._histories)} accounts)"
