"""The billing run: thousands of customers, one process.

This is where the polymorphism pays. The run iterates a customer book in
which every account holds a different tariff subtype, asks each tariff the
same question, and never names a concrete tariff class. A fifth structure
changes nothing in this file.

The other thing a run must do is survive. A book of fifty thousand accounts
will contain meters that were not read, registers that have failed and
readings that are nonsense, and a run that stops at the first of them bills
nobody. Survivable faults go to an exception register and the run continues;
unsurvivable ones stop it, because continuing would mean issuing bills from a
source that is not what it claims to be.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Iterable, Sequence

import pandas as pd

from .charges import Bill, ChargeBasis
from .domain import (BillingPeriod, Customer, CustomerBook, CustomerClass,
                     ReadingRegister)
from .errors import ExceptionRegister, ReadingFault, TariffError
from .levies import LevyCascade, statutory_cascade
from .money import Money, total
from .tariffs import TariffBook, standard_book
from .units import Quantity, Unit

#: Above this, a daily figure is not a reading error but a different premises.
PLAUSIBLE_DAILY_MAXIMUM = {
    CustomerClass.DOMESTIC: Quantity.kwh(120),
    CustomerClass.COMMERCIAL: Quantity.kwh(1_500),
    CustomerClass.INDUSTRIAL: Quantity.kwh(40_000),
    CustomerClass.PREPAID: Quantity.kwh(120),
}


@dataclass(frozen=True)
class BillingRunResult:
    """What one run produced, including what it could not bill."""

    period: BillingPeriod
    bills: tuple[Bill, ...]
    exceptions: ExceptionRegister
    started_at: datetime
    finished_at: datetime
    skipped_prepaid: int = 0

    @property
    def billed(self) -> int:
        return len(self.bills)

    @property
    def duration_seconds(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()

    @property
    def revenue(self) -> Money:
        return total(bill.total for bill in self.bills)

    @property
    def energy_revenue(self) -> Money:
        return total(bill.energy_subtotal for bill in self.bills)

    @property
    def units_billed(self) -> Quantity:
        running = Quantity.zero(Unit.KWH)
        for bill in self.bills:
            consumption = bill.consumption
            if consumption is not None:
                running = running + consumption
        return running

    @property
    def exception_rate(self) -> float:
        attempted = self.billed + len(self.exceptions.accounts)
        return len(self.exceptions.accounts) / attempted if attempted else 0.0

    def all_bills_balance(self) -> bool:
        """Every bill's line items sum to its own total.

        Cheap to check over a whole run and worth doing, because the failure
        it guards against is the one that destroys trust in a utility fastest.
        """
        return all(bill.items_sum_to_total() for bill in self.bills)

    def revenue_by_class(self, book: CustomerBook) -> dict[str, float]:
        tally: dict[str, float] = {}
        for bill in self.bills:
            key = book.get(bill.account_no).customer_class.value
            tally[key] = tally.get(key, 0.0) + float(bill.total.amount)
        return dict(sorted(tally.items(), key=lambda kv: -kv[1]))

    def to_frame(self, book: CustomerBook | None = None) -> pd.DataFrame:
        rows = []
        for bill in self.bills:
            consumption = bill.consumption
            row = {
                "account_no": bill.account_no,
                "period": str(bill.period),
                "units": None if consumption is None else float(consumption.value),
                "energy": float(bill.energy_subtotal.amount),
                "total": float(bill.total.amount),
                "lines": len(bill),
            }
            if book is not None and bill.account_no in book:
                customer = book.get(bill.account_no)
                row["class"] = customer.customer_class.value
                row["feeder"] = customer.feeder
                row["name"] = customer.name
            rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> str:
        return (f"{self.billed:,} bills for {self.period}, "
                f"{self.units_billed} billed, revenue {self.revenue}, "
                f"{self.exceptions.summary()}, "
                f"{self.duration_seconds:.1f}s")

    def __len__(self) -> int:
        return len(self.bills)

    def __iter__(self) -> Iterable[Bill]:
        return iter(self.bills)


class BillingRun:
    """Produces a bill per customer for one period.

    The tariff book and the levy cascade are injected rather than constructed
    here, so a tariff revision or a change in tax can be run against the same
    book of customers and the two results compared, which is what a regulator
    asks for before approving one.
    """

    def __init__(self, tariffs: TariffBook | None = None,
                 cascade: LevyCascade | None = None,
                 abandon_after: int | None = 1000) -> None:
        self.tariffs = tariffs or standard_book()
        self.cascade = cascade or statutory_cascade()
        self.abandon_after = abandon_after

    def bill_one(self, customer: Customer, register: ReadingRegister,
                 period: BillingPeriod,
                 brought_forward: Money | None = None) -> Bill:
        """Produce one bill. Raises rather than swallowing any fault."""
        ceiling = PLAUSIBLE_DAILY_MAXIMUM.get(customer.customer_class)
        consumption = register.consumption(period, plausible_daily_maximum=ceiling)
        tariff = self.tariffs.for_customer(customer)

        bill = Bill(customer.account_no, period,
                    brought_forward=brought_forward or Money.zero())
        bill.extend(tariff.charges_for(consumption.quantity, period, customer))

        penalty = self._power_factor_penalty(tariff, bill, customer)
        if penalty is not None:
            bill.add(penalty)

        cascade = self.cascade
        if brought_forward is not None and brought_forward.is_positive():
            cascade = self.cascade.with_arrears(brought_forward)
        cascade.apply(bill)
        return bill

    @staticmethod
    def _power_factor_penalty(tariff, bill: Bill, customer: Customer):
        """Apply the industrial power-factor penalty where the tariff has one.

        Asking the tariff whether it can do this, rather than asking what
        class it is, keeps the run free of knowledge about concrete tariffs.
        """
        measured = getattr(customer, "power_factor", None)
        apply = getattr(tariff, "power_factor_penalty", None)
        if apply is None or measured is None:
            return None
        return apply(bill.energy_subtotal, Decimal(str(measured)))

    def run(self, book: CustomerBook, period: BillingPeriod,
            arrears: dict[str, Money] | None = None) -> BillingRunResult:
        """Bill every account on the book that can be billed."""
        started = datetime.now()
        exceptions = ExceptionRegister(abandon_after=self.abandon_after)
        bills: list[Bill] = []
        skipped = 0
        arrears = arrears or {}

        for customer in book:
            if not customer.customer_class.is_metered_monthly:
                # Prepaid customers paid in advance; there is nothing to bill.
                skipped += 1
                continue
            try:
                bills.append(self.bill_one(
                    customer, book.register_for(customer.account_no), period,
                    arrears.get(customer.account_no)))
            except ReadingFault as fault:
                exceptions.record(customer.account_no, fault)
            except TariffError as fault:
                exceptions.record(customer.account_no, fault)

        return BillingRunResult(
            period=period, bills=tuple(bills), exceptions=exceptions,
            started_at=started, finished_at=datetime.now(),
            skipped_prepaid=skipped)

    def __repr__(self) -> str:
        return (f"BillingRun({self.tariffs!r}, {self.cascade!r})")
