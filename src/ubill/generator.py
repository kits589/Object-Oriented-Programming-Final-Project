"""A synthetic customer book with known tampering in it.

Utility consumption data could not be obtained for this project, and a
revenue protection system that has never been measured is an opinion. So the
generator produces a book of customers, a consumption series for each with a
seasonal shape and its own level, and then interferes with a known subset of
them in named ways.

What it emits are meter *readings*, not consumption figures. That matters:
the billing engine has to derive consumption from cumulative registers,
handle a rollover and cope with a missed read, and generating the finished
consumption would quietly skip the part of the system most likely to be
wrong. Two meters are given a rollover during the period and a few reads are
dropped on purpose for the same reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum

import numpy as np
import pandas as pd

from .domain import (BillingPeriod, Customer, CustomerBook, CustomerClass,
                     Meter, MeterReading, ReadingSource)
from .history import ConsumptionHistory, ConsumptionPanel
from .units import Quantity, Unit

FIRST_NAMES = ("Nakato", "Wasswa", "Achen", "Okello", "Namukasa", "Ssentongo",
               "Akello", "Byaruhanga", "Nabirye", "Atim", "Mugisha",
               "Nalwoga", "Opio", "Chandiru", "Tumusiime", "Kyomuhendo")

SURNAMES = ("Grace", "Peter", "Brenda", "Samuel", "Joan", "David", "Esther",
            "Moses", "Sarah", "Richard", "Mary", "Patrick", "Annet", "John")

TRADING_NAMES = ("Hardware", "Supermarket", "Bakery", "Salon", "Pharmacy",
                 "Hotel", "Workshop", "Millers", "Cold Store", "Printers")

DISTRICTS = ("Kampala", "Wakiso", "Mukono", "Jinja", "Mbarara", "Gulu",
             "Mbale", "Masaka")

#: Multiplicative monthly shape, January to December. Consumption rises
#: through the dry months when lighting and pumping load are highest and
#: falls through the two wet seasons.
SEASONAL_SHAPE = (1.12, 1.15, 1.06, 0.92, 0.88, 0.94,
                  1.02, 1.08, 0.97, 0.90, 0.89, 1.07)

#: Daily load by class, as the median of a lognormal in kWh per day.
CLASS_LOAD = {
    CustomerClass.DOMESTIC: (6.5, 0.70),
    CustomerClass.COMMERCIAL: (62.0, 0.65),
    CustomerClass.INDUSTRIAL: (1_250.0, 0.55),
    CustomerClass.PREPAID: (5.0, 0.75),
}

CLASS_MIX = (
    (CustomerClass.DOMESTIC, 0.70),
    (CustomerClass.COMMERCIAL, 0.19),
    (CustomerClass.PREPAID, 0.08),
    (CustomerClass.INDUSTRIAL, 0.03),
)


class Tampering(str, Enum):
    """The interference patterns the generator injects, and labels."""

    BYPASS = "bypass"
    SLOWED_REGISTER = "slowed_register"
    DEAD_METER = "dead_meter"
    NEIGHBOUR_TAP = "neighbour_tap"
    MASKED_BY_SEASON = "masked_by_season"

    @property
    def expected_share(self) -> float:
        """What share of true consumption still reaches the register."""
        return {
            Tampering.BYPASS: 0.30,
            Tampering.SLOWED_REGISTER: 0.62,
            Tampering.DEAD_METER: 0.0,
            Tampering.NEIGHBOUR_TAP: 0.45,
            Tampering.MASKED_BY_SEASON: 0.55,
        }[self]

    def __str__(self) -> str:
        return self.value.replace("_", " ")


@dataclass(frozen=True)
class TamperEvent:
    """One injected interference, with when it began."""

    account_no: str
    kind: Tampering
    began_in: int                 # index into the period list
    share_registered: float

    def __str__(self) -> str:
        return (f"{self.account_no}: {self.kind} from period "
                f"{self.began_in}, {self.share_registered:.0%} registered")


@dataclass(frozen=True)
class UtilityDataset:
    """A generated book, its billing periods, and the truth about it."""

    book: CustomerBook
    periods: tuple[BillingPeriod, ...]
    events: dict[str, TamperEvent] = field(default_factory=dict)
    missed_reads: tuple[str, ...] = ()
    rollovers: tuple[str, ...] = ()
    true_consumption: dict[str, list[Decimal]] = field(default_factory=dict)

    @property
    def tampered_accounts(self) -> set[str]:
        return set(self.events)

    def label_of(self, account_no: str) -> Tampering | None:
        event = self.events.get(account_no)
        return event.kind if event else None

    def is_tampered(self, account_no: str) -> bool:
        return account_no in self.events

    def kind_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event in self.events.values():
            counts[event.kind.value] = counts.get(event.kind.value, 0) + 1
        return dict(sorted(counts.items()))

    def panel(self) -> ConsumptionPanel:
        """Consumption histories derived from the readings, as billing sees them.

        Built through :class:`~ubill.domain.ReadingRegister` rather than from
        the generator's own figures, so a detector is scored on what the
        system can actually observe — including the effect of a rollover or a
        missed read.
        """
        panel = ConsumptionPanel()
        for customer in self.book:
            register = self.book.register_for(customer.account_no)
            history = ConsumptionHistory(customer)
            for period in self.periods:
                try:
                    consumption = register.consumption(period)
                except Exception:
                    continue
                history.add(period, consumption.quantity)
            if len(history):
                panel.add(history)
        return panel

    def summary(self) -> str:
        return (f"{len(self.book):,} accounts over {len(self.periods)} periods, "
                f"{len(self.events)} tampered "
                f"({len(self.events) / max(len(self.book), 1):.1%}), "
                f"{len(self.missed_reads)} missed reads, "
                f"{len(self.rollovers)} register rollovers")

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for customer in self.book:
            event = self.events.get(customer.account_no)
            rows.append({
                "account_no": customer.account_no,
                "name": customer.name,
                "class": customer.customer_class.value,
                "feeder": customer.feeder,
                "meter": customer.meter.serial,
                "label": "" if event is None else event.kind.value,
                "tampered_from": None if event is None else event.began_in,
            })
        return pd.DataFrame(rows)


class SyntheticUtility:
    """Builds a customer book, its readings, and the interference in it.

    The honest half is where the care goes. If ordinary customers were a
    single tidy distribution, every detector would reach perfect precision
    and the measurement would mean nothing. Each account here gets its own
    level, its own responsiveness to season and its own month-to-month noise,
    and a minority move house, change use or install a solar system — honest
    behaviour that looks exactly like tampering and should be found in the
    false positives.
    """

    def __init__(self, seed: int = 20261012, accounts: int = 600,
                 months: int = 30, start: date | None = None,
                 tamper_rate: float = 0.05, feeders: int = 12) -> None:
        if accounts < 40:
            raise ValueError("at least 40 accounts are needed for peer groups")
        if months < 12:
            raise ValueError("at least 12 months are needed for a seasonal shape")
        if not 0 <= tamper_rate < 0.5:
            raise ValueError("tamper_rate must be in [0, 0.5)")
        self.rng = np.random.default_rng(seed)
        self.accounts = accounts
        self.months = months
        self.start = start or date(2024, 1, 1)
        self.tamper_rate = tamper_rate
        self.feeders = feeders

    # ----- calendar ----------------------------------------------------
    def _periods(self) -> list[BillingPeriod]:
        periods = []
        year, month = self.start.year, self.start.month
        for _ in range(self.months):
            first = date(year, month, 1)
            if month == 12:
                year, month = year + 1, 1
            else:
                month += 1
            last = date(year, month, 1) - timedelta(days=1)
            periods.append(BillingPeriod(first, last))
        return periods

    # ----- population --------------------------------------------------
    def _class_for(self, index: int) -> CustomerClass:
        draw = self.rng.random()
        running = 0.0
        for customer_class, share in CLASS_MIX:
            running += share
            if draw <= running:
                return customer_class
        return CustomerClass.DOMESTIC

    def _name_for(self, customer_class: CustomerClass) -> str:
        if customer_class in (CustomerClass.COMMERCIAL, CustomerClass.INDUSTRIAL):
            return (f"{self.rng.choice(SURNAMES)} "
                    f"{self.rng.choice(TRADING_NAMES)}")
        return f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(SURNAMES)}"

    def _build_book(self) -> tuple[CustomerBook, dict[str, dict]]:
        book = CustomerBook()
        profiles: dict[str, dict] = {}
        for i in range(1, self.accounts + 1):
            customer_class = self._class_for(i)
            median, sigma = CLASS_LOAD[customer_class]
            digits = 6 if customer_class is CustomerClass.INDUSTRIAL else 5
            meter = Meter(
                serial=f"{customer_class.value[:2].upper()}{i:06d}",
                digits=digits,
                multiplier=10 if customer_class is CustomerClass.INDUSTRIAL else 1,
                installed_on=self.start - timedelta(
                    days=int(self.rng.integers(400, 3000))))
            customer = Customer(
                account_no=f"{chr(65 + i % 26)}{chr(65 + (i // 26) % 26)}-{i:06d}",
                name=self._name_for(customer_class),
                customer_class=customer_class,
                meter=meter,
                district=str(self.rng.choice(DISTRICTS)),
                feeder=f"F-{int(self.rng.integers(1, self.feeders + 1)):02d}",
                connected_on=meter.installed_on,
                contracted_demand=(
                    Quantity(Decimal(int(self.rng.integers(100, 900))), Unit.KVA)
                    if customer_class is CustomerClass.INDUSTRIAL else None),
            )
            book.add(customer)
            profiles[customer.account_no] = {
                "daily": float(self.rng.lognormal(np.log(median), sigma)),
                "season_response": float(self.rng.uniform(0.4, 1.3)),
                "noise": float(self.rng.uniform(0.05, 0.18)),
                "opening": Decimal(int(self.rng.integers(
                    0, int(meter.rollover_at) // 2))),
                "honest_shift": None,
            }
        return book, profiles

    # ----- consumption -------------------------------------------------
    def _true_series(self, profile: dict, periods: list[BillingPeriod]) -> list[float]:
        """What the premises actually used, before any interference."""
        series = []
        for index, period in enumerate(periods):
            season = SEASONAL_SHAPE[(period.end.month - 1) % 12]
            shaped = 1.0 + (season - 1.0) * profile["season_response"]
            noise = float(self.rng.normal(1.0, profile["noise"]))
            level = profile["daily"]
            shift = profile["honest_shift"]
            if shift is not None and index >= shift["from"]:
                level *= shift["factor"]
            series.append(max(0.0, level * shaped * max(0.15, noise) * period.days))
        return series

    def _apply_honest_changes(self, profiles: dict[str, dict]) -> None:
        """Real changes in use, which look like tampering and are not.

        A household that installs solar, a shop that closes a second branch,
        a workshop that buys a bigger machine. Without these the false
        positives in the measurement would all be noise, and the precision
        reported would be far better than any deployment would see.
        """
        changing = self.rng.choice(
            list(profiles), size=max(2, int(len(profiles) * 0.04)),
            replace=False)
        for account_no in changing:
            profiles[str(account_no)]["honest_shift"] = {
                "from": int(self.rng.integers(self.months // 3, self.months - 2)),
                "factor": float(self.rng.choice([0.55, 0.65, 0.72, 1.6, 2.1])),
            }

    def _inject(self, book: CustomerBook, profiles: dict[str, dict],
                periods: list[BillingPeriod]) -> dict[str, TamperEvent]:
        """Choose the accounts to interfere with and how."""
        # Interference is not uniform across classes: a domestic bypass is
        # common and a tampered industrial supply is rare but expensive, so
        # the sample is weighted towards where the money is.
        candidates = [c.account_no for c in book
                      if c.customer_class is not CustomerClass.PREPAID]
        weights = np.array([
            3.0 if book.get(a).customer_class is CustomerClass.COMMERCIAL
            else 4.0 if book.get(a).customer_class is CustomerClass.INDUSTRIAL
            else 1.0 for a in candidates])
        weights = weights / weights.sum()
        count = max(3, int(len(candidates) * self.tamper_rate))
        chosen = self.rng.choice(candidates, size=min(count, len(candidates)),
                                 replace=False, p=weights)

        # Every pattern is represented before any is repeated. A generated
        # book that happened to contain no bypass would leave a column of the
        # evaluation empty and the gap would look like a detector failing.
        kinds = list(Tampering)
        assignments = list(kinds[:len(chosen)])
        while len(assignments) < len(chosen):
            assignments.append(kinds[int(self.rng.integers(0, len(kinds)))])

        events: dict[str, TamperEvent] = {}
        for account_no, kind in zip(chosen, assignments):
            if kind is Tampering.MASKED_BY_SEASON:
                # Timed to begin at the seasonal trough, where the fall is
                # most easily mistaken for the wet season.
                began = next(
                    (i for i, p in enumerate(periods)
                     if i > self.months // 2 and p.end.month in (4, 5, 10, 11)),
                    self.months - 4)
            else:
                began = int(self.rng.integers(self.months // 3,
                                              self.months - 3))
            share = kind.expected_share * float(self.rng.uniform(0.75, 1.25))
            events[str(account_no)] = TamperEvent(
                account_no=str(account_no), kind=kind, began_in=began,
                share_registered=min(0.95, share))
        return events

    # ----- readings ----------------------------------------------------
    def _post_readings(self, book: CustomerBook, profiles: dict[str, dict],
                       periods: list[BillingPeriod],
                       events: dict[str, TamperEvent]) -> tuple[dict[str, list[Decimal]],
                                                                list[str], list[str]]:
        """Turn consumption into cumulative register readings and post them."""
        truth: dict[str, list[Decimal]] = {}
        missed: list[str] = []
        rolled: list[str] = []

        # A handful of meters are placed close to their rollover so that the
        # period genuinely contains one.
        near_rollover = set(self.rng.choice(
            [c.account_no for c in book], size=max(2, len(book) // 120),
            replace=False).tolist())

        for customer in book:
            profile = profiles[customer.account_no]
            event = events.get(customer.account_no)
            series = self._true_series(profile, periods)
            truth[customer.account_no] = [Decimal(str(round(v, 3)))
                                          for v in series]

            meter = customer.meter
            if customer.account_no in near_rollover:
                register = meter.rollover_at - Decimal(
                    int(sum(series[:3]) / max(meter.multiplier, 1)))
                rolled.append(customer.account_no)
            else:
                register = profile["opening"]
            register = max(Decimal(0), register)

            book.post_reading(customer.account_no, MeterReading(
                meter.serial, periods[0].start - timedelta(days=1), register))

            for index, period in enumerate(periods):
                used = series[index]
                if event is not None and index >= event.began_in:
                    used *= event.share_registered
                advance = Decimal(str(round(used / meter.multiplier, 0)))
                register = (register + advance) % meter.rollover_at

                # Roughly one read in sixty is missed, which is realistic and
                # forces the register to cope with a two-month gap.
                if index > 0 and self.rng.random() < 0.017:
                    missed.append(customer.account_no)
                    continue
                book.post_reading(customer.account_no, MeterReading(
                    meter.serial, period.end, register,
                    source=ReadingSource.METER_READER))
        return truth, missed, rolled

    # ----- assembly ----------------------------------------------------
    def generate(self) -> UtilityDataset:
        """Build the dataset. Deterministic for a given seed."""
        periods = self._periods()
        book, profiles = self._build_book()
        self._apply_honest_changes(profiles)
        events = self._inject(book, profiles, periods)
        truth, missed, rolled = self._post_readings(book, profiles, periods,
                                                    events)
        return UtilityDataset(
            book=book, periods=tuple(periods), events=events,
            missed_reads=tuple(missed), rollovers=tuple(rolled),
            true_consumption=truth)

    def __repr__(self) -> str:
        return (f"SyntheticUtility(accounts={self.accounts}, "
                f"months={self.months}, tamper_rate={self.tamper_rate})")
