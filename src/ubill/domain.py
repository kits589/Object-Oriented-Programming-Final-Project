"""Customers, meters, readings and the register that turns readings into use.

The interesting class here is :class:`ReadingRegister`. A meter reports a
cumulative total, and consumption is the difference between consecutive
readings — except when the register runs past its last digit and wraps to
zero, which on a five-digit meter in a commercial premises happens every few
years. A naive subtraction then yields a large negative number, and a system
that clamps it to zero bills nothing for a month that used a great deal.

The register handles the wrap internally, from the meter's own digit count,
and refuses to guess when the drop is too large to be a rollover. That refusal
is the point: silently treating tampering as a rollover would hide exactly the
behaviour the revenue protection half of this system exists to find.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum
from typing import Iterator, Sequence

from .errors import (ImplausibleConsumption, MeterNotRead, ReadingOutOfSequence,
                     ReadingWentBackwards)
from .units import Quantity, Unit

ACCOUNT_PATTERN = re.compile(r"^[A-Z]{2}-\d{6}$")

METER_PATTERN = re.compile(r"^[A-Z0-9]{6,12}$")


class CustomerClass(str, Enum):
    """Billing class. Each is served by a different tariff structure."""

    DOMESTIC = "domestic"
    COMMERCIAL = "commercial"
    INDUSTRIAL = "industrial"
    PREPAID = "prepaid"

    @property
    def is_metered_monthly(self) -> bool:
        """Prepaid customers buy units in advance; they are not billed in arrears."""
        return self is not CustomerClass.PREPAID

    def __str__(self) -> str:
        return self.value


class ReadingSource(str, Enum):
    """How a reading was obtained. Estimates are billed but never trusted."""

    METER_READER = "meter_reader"
    CUSTOMER = "customer"
    REMOTE = "remote"
    ESTIMATE = "estimate"

    @property
    def is_actual(self) -> bool:
        return self is not ReadingSource.ESTIMATE


@dataclass(frozen=True, slots=True)
class BillingPeriod:
    """A closed interval of days, inclusive of both ends."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"period ends ({self.end}) before it starts "
                             f"({self.start})")

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    @property
    def day_quantity(self) -> Quantity:
        """The period expressed as a quantity, for standing charges."""
        return Quantity(Decimal(self.days), Unit.DAY)

    @property
    def month_label(self) -> str:
        return f"{self.end:%b %Y}"

    def contains(self, moment: date) -> bool:
        return self.start <= moment <= self.end

    def next_period(self) -> BillingPeriod:
        following = self.end + timedelta(days=1)
        return BillingPeriod(following,
                             following + timedelta(days=self.days - 1))

    def __str__(self) -> str:
        return f"{self.start:%d %b %Y} to {self.end:%d %b %Y}"


@dataclass(frozen=True, slots=True)
class Meter:
    """A physical meter. ``digits`` is what makes rollover computable."""

    serial: str
    digits: int = 5
    multiplier: int = 1
    unit: Unit = Unit.KWH
    installed_on: date | None = None

    def __post_init__(self) -> None:
        if not METER_PATTERN.match(self.serial):
            raise ValueError(f"{self.serial!r} is not a valid meter serial")
        if not 4 <= self.digits <= 8:
            raise ValueError("a register has between four and eight digits")
        if self.multiplier < 1:
            raise ValueError("a meter multiplier is at least one")
        if not self.unit.is_metered:
            raise ValueError(f"{self.unit} is not something a meter records")

    @property
    def rollover_at(self) -> Decimal:
        """The reading at which the register returns to zero."""
        return Decimal(10) ** self.digits

    def __str__(self) -> str:
        return f"{self.serial} ({self.digits}-digit, x{self.multiplier})"


@dataclass(frozen=True, slots=True)
class MeterReading:
    """One cumulative reading taken off a register on a given day."""

    meter: str
    read_on: date
    register: Decimal
    source: ReadingSource = ReadingSource.METER_READER

    def __post_init__(self) -> None:
        if isinstance(self.register, float):
            raise TypeError("a register reading is not a float; use Decimal")
        value = Decimal(self.register)
        if value < 0:
            raise ValueError(f"a register reading cannot be negative "
                             f"({value})")
        object.__setattr__(self, "register", value)

    def __str__(self) -> str:
        return f"{self.meter} {self.read_on:%d %b %Y}: {self.register:,.0f}"


@dataclass(frozen=True, slots=True)
class Consumption:
    """Use between two readings, with how it was arrived at."""

    quantity: Quantity
    period: BillingPeriod
    opening: MeterReading
    closing: MeterReading
    rolled_over: bool = False
    estimated: bool = False

    @property
    def daily_average(self) -> Quantity:
        return self.quantity / self.period.days

    def __str__(self) -> str:
        note = " (rollover)" if self.rolled_over else ""
        return f"{self.quantity} over {self.period.days} days{note}"


class ReadingRegister:
    """The ordered readings for one meter, and the consumption between them.

    Readings may arrive out of order — a reader's book is keyed in days later
    — so the register sorts on insertion rather than trusting arrival order.
    """

    #: A wrap is credible only if the consumption it implies is modest. The
    #: test is on that implied consumption and not on the size of the fall:
    #: a five-digit meter going from 99,500 to 300 has fallen a long way but
    #: implies only 800 units, while one going from 50,000 to 0 has fallen
    #: less and implies 50,000, which is a register that has been wound back.
    MAX_ROLLOVER_SHARE = Decimal("0.25")

    def __init__(self, meter: Meter, readings: Sequence[MeterReading] = ()) -> None:
        self.meter = meter
        self._readings: list[MeterReading] = []
        for reading in readings:
            self.add(reading)

    def add(self, reading: MeterReading) -> None:
        if reading.meter != self.meter.serial:
            raise ValueError(
                f"reading is for meter {reading.meter}, not {self.meter.serial}"
            )
        if any(r.read_on == reading.read_on for r in self._readings):
            raise ReadingOutOfSequence(
                f"a reading for {reading.read_on} is already held",
                meter=self.meter.serial, read_on=reading.read_on)
        self._readings.append(reading)
        self._readings.sort(key=lambda r: r.read_on)

    @property
    def readings(self) -> tuple[MeterReading, ...]:
        return tuple(self._readings)

    @property
    def latest(self) -> MeterReading | None:
        return self._readings[-1] if self._readings else None

    def covering(self, period: BillingPeriod) -> tuple[MeterReading, MeterReading]:
        """The readings that open and close ``period``.

        The opening reading is the last one on or before the period starts,
        the closing reading the last one inside it.
        """
        opening = [r for r in self._readings if r.read_on <= period.start]
        closing = [r for r in self._readings if period.contains(r.read_on)]
        if not opening or not closing:
            raise MeterNotRead(
                f"no pair of readings covers {period}",
                meter=self.meter.serial)
        return opening[-1], closing[-1]

    def _difference(self, opening: MeterReading,
                    closing: MeterReading) -> tuple[Decimal, bool]:
        """Units consumed between two readings, and whether the register wrapped."""
        if closing.register >= opening.register:
            return closing.register - opening.register, False

        # Below the opening reading: either a wrap or interference.
        wrapped = self.meter.rollover_at - opening.register + closing.register
        if wrapped > self.meter.rollover_at * self.MAX_ROLLOVER_SHARE:
            raise ReadingWentBackwards(
                f"register fell from {opening.register:,.0f} to "
                f"{closing.register:,.0f}; read as a rollover that would imply "
                f"{wrapped:,.0f} units, which is too much to be credible",
                meter=self.meter.serial, read_on=closing.read_on)
        return wrapped, True

    def consumption(self, period: BillingPeriod,
                    plausible_daily_maximum: Quantity | None = None) -> Consumption:
        """Consumption over ``period``, handling rollover and sanity-checking."""
        opening, closing = self.covering(period)
        units, rolled = self._difference(opening, closing)
        quantity = Quantity(units * self.meter.multiplier, self.meter.unit)

        span = BillingPeriod(opening.read_on, closing.read_on)
        if plausible_daily_maximum is not None:
            daily = quantity / max(span.days, 1)
            if daily > plausible_daily_maximum:
                raise ImplausibleConsumption(
                    f"{daily} per day exceeds the plausible maximum of "
                    f"{plausible_daily_maximum}",
                    meter=self.meter.serial, read_on=closing.read_on)
        return Consumption(
            quantity=quantity, period=span, opening=opening, closing=closing,
            rolled_over=rolled,
            estimated=not (opening.source.is_actual and closing.source.is_actual),
        )

    def history(self, periods: Sequence[BillingPeriod]) -> list[Quantity]:
        """Consumption for each period, skipping those with no reading pair."""
        out = []
        for period in periods:
            try:
                out.append(self.consumption(period).quantity)
            except (MeterNotRead, ReadingWentBackwards):
                continue
        return out

    def __len__(self) -> int:
        return len(self._readings)

    def __iter__(self) -> Iterator[MeterReading]:
        return iter(self._readings)

    def __repr__(self) -> str:
        return (f"ReadingRegister({self.meter.serial}, "
                f"{len(self._readings)} readings)")


@dataclass(frozen=True, slots=True)
class Customer:
    """An account on the customer book."""

    account_no: str
    name: str
    customer_class: CustomerClass
    meter: Meter
    district: str = "Kampala"
    feeder: str = "F-01"
    connected_on: date | None = None
    contracted_demand: Quantity | None = None

    def __post_init__(self) -> None:
        if not ACCOUNT_PATTERN.match(self.account_no):
            raise ValueError(
                f"{self.account_no!r} is not an account number (AA-000000)")
        if not self.name.strip():
            raise ValueError("a customer must have a name")
        if (self.customer_class is CustomerClass.INDUSTRIAL
                and self.contracted_demand is None):
            raise ValueError(
                f"{self.account_no}: an industrial supply must have a "
                "contracted demand")
        if self.contracted_demand is not None \
                and self.contracted_demand.unit is not Unit.KVA:
            raise ValueError("contracted demand is measured in kVA")

    @property
    def is_prepaid(self) -> bool:
        return self.customer_class is CustomerClass.PREPAID

    def __str__(self) -> str:
        return f"{self.account_no} {self.name} ({self.customer_class})"


class CustomerBook:
    """The register of accounts, with the lookups a billing run needs."""

    def __init__(self, customers: Sequence[Customer] = ()) -> None:
        self._customers: dict[str, Customer] = {}
        self._registers: dict[str, ReadingRegister] = {}
        for customer in customers:
            self.add(customer)

    def add(self, customer: Customer) -> None:
        if customer.account_no in self._customers:
            raise ValueError(f"account {customer.account_no} is already on the book")
        self._customers[customer.account_no] = customer
        self._registers[customer.account_no] = ReadingRegister(customer.meter)

    def get(self, account_no: str) -> Customer:
        try:
            return self._customers[account_no]
        except KeyError:
            raise KeyError(f"no account {account_no}") from None

    def register_for(self, account_no: str) -> ReadingRegister:
        self.get(account_no)
        return self._registers[account_no]

    def post_reading(self, account_no: str, reading: MeterReading) -> None:
        self.register_for(account_no).add(reading)

    def of_class(self, customer_class: CustomerClass) -> list[Customer]:
        return [c for c in self._customers.values()
                if c.customer_class is customer_class]

    def on_feeder(self, feeder: str) -> list[Customer]:
        return [c for c in self._customers.values() if c.feeder == feeder]

    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for customer in self._customers.values():
            key = customer.customer_class.value
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def customers(self) -> tuple[Customer, ...]:
        return tuple(self._customers.values())

    def __len__(self) -> int:
        return len(self._customers)

    def __iter__(self) -> Iterator[Customer]:
        return iter(self._customers.values())

    def __contains__(self, account_no: object) -> bool:
        return account_no in self._customers

    def __repr__(self) -> str:
        return f"CustomerBook({len(self._customers)} accounts)"
