"""The tariff contract, and the band schedule that stepped tariffs are built from.

Tariff structures are the natural object boundary in this domain: every
customer class is billed by a different rule, yet every class must be billed
by one process. That is what polymorphism exists to serve, and it is why
:class:`Tariff` declares ``charges_for`` and holds no arithmetic of its own.

``charges_for`` is a template method. It checks that the tariff is being
applied to a customer it serves and that the quantity is in a unit it can
charge, delegates the structure to the subclass, and then checks the result.
A subclass therefore writes only the part that differs between classes, and
cannot forget the checks that must hold for all of them.

:class:`BandedSchedule` is composition rather than inheritance. A stepped
tariff is not a *kind of* tariff with bands; it is a tariff that *has* a band
schedule, and two tariffs with different structures can share one.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import ClassVar, Iterable, Sequence

from ..charges import Charge, ChargeBasis
from ..domain import BillingPeriod, Customer, CustomerClass
from ..errors import CustomerClassMismatch, TariffMisconfigured, UnknownBand
from ..money import Money, Rate
from ..units import Quantity, Unit


@dataclass(frozen=True, slots=True)
class Band:
    """One step of a stepped tariff: everything up to ``ceiling`` at ``rate``.

    A ceiling of ``None`` means the band is open-ended and catches the
    remainder, which every schedule needs exactly one of, at the end.
    """

    label: str
    rate: Rate
    ceiling: Quantity | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise TariffMisconfigured("a band must be labelled")
        if self.ceiling is not None:
            if self.ceiling.unit is not self.rate.unit:
                raise TariffMisconfigured(
                    f"band {self.label}: ceiling is in {self.ceiling.unit} "
                    f"but the rate is per {self.rate.unit}")
            if self.ceiling.is_zero():
                raise TariffMisconfigured(
                    f"band {self.label}: a zero ceiling bills nothing")

    @property
    def is_open_ended(self) -> bool:
        return self.ceiling is None

    def __str__(self) -> str:
        edge = "and above" if self.ceiling is None else f"up to {self.ceiling}"
        return f"{self.label} ({edge}) at {self.rate}"


class BandedSchedule:
    """An ordered set of bands, and the split of a quantity across them.

    The split is the part worth testing. Consumption of 230 units against
    bands of 15, 65 and open-ended is not 230 units at the top rate; it is 15,
    then 65, then 150, each at its own rate. Getting this wrong produces bills
    that look plausible one at a time and are wrong across the whole book,
    which is exactly the failure this project set out to make visible.
    """

    def __init__(self, bands: Sequence[Band]) -> None:
        if not bands:
            raise TariffMisconfigured("a schedule needs at least one band")
        units = {band.rate.unit for band in bands}
        if len(units) > 1:
            raise TariffMisconfigured(
                f"a schedule cannot mix units: {sorted(u.label for u in units)}")
        open_ended = [i for i, band in enumerate(bands) if band.is_open_ended]
        if len(open_ended) != 1 or open_ended[0] != len(bands) - 1:
            raise TariffMisconfigured(
                "a schedule must end with exactly one open-ended band")
        ceilings = [band.ceiling.value for band in bands[:-1]]
        if ceilings != sorted(ceilings) or len(set(ceilings)) != len(ceilings):
            raise TariffMisconfigured(
                "band ceilings must be strictly increasing")
        self.bands = list(bands)

    @property
    def unit(self) -> Unit:
        return self.bands[0].rate.unit

    def split(self, quantity: Quantity) -> list[tuple[Band, Quantity]]:
        """Divide ``quantity`` across the bands, lowest first."""
        if quantity.unit is not self.unit:
            raise UnknownBand(
                f"this schedule charges per {self.unit.label}, "
                f"not {quantity.unit.label}")
        split: list[tuple[Band, Quantity]] = []
        consumed = Quantity.zero(self.unit)
        for band in self.bands:
            if band.is_open_ended:
                portion = quantity - consumed
            else:
                portion = quantity.clipped_to(band.ceiling) - consumed
            if portion.is_zero() and not band.is_open_ended:
                continue
            if portion.is_zero():
                break
            split.append((band, portion))
            consumed = consumed + portion
        if consumed != quantity:
            raise UnknownBand(
                f"{quantity} could not be fully allocated; "
                f"{consumed} was placed")
        return split

    def charges(self, quantity: Quantity, prefix: str = "EN") -> list[Charge]:
        """One charge per band the quantity reaches."""
        return [
            Charge.metered(f"{prefix}{i + 1}", band.label, band.rate, portion)
            for i, (band, portion) in enumerate(self.split(quantity))
        ]

    def describe(self) -> list[str]:
        return [str(band) for band in self.bands]

    def __len__(self) -> int:
        return len(self.bands)

    def __iter__(self) -> Iterable[Band]:
        return iter(self.bands)

    def __repr__(self) -> str:
        return f"BandedSchedule({len(self.bands)} bands, per {self.unit.label})"


class Tariff(ABC):
    """The contract every tariff structure implements."""

    code: ClassVar[str] = ""
    name: ClassVar[str] = ""
    serves: ClassVar[CustomerClass] = CustomerClass.DOMESTIC
    charges_in: ClassVar[Unit] = Unit.KWH

    def __init__(self) -> None:
        if not self.code:
            raise TariffMisconfigured(
                f"{type(self).__name__} must declare a tariff code")

    def charges_for(self, consumption: Quantity, period: BillingPeriod,
                    customer: Customer) -> list[Charge]:
        """Every charge this tariff raises for one customer and one period."""
        if customer.customer_class is not self.serves:
            raise CustomerClassMismatch(self.code, self.serves.value,
                                        customer.customer_class.value)
        if consumption.unit is not self.charges_in:
            raise TariffMisconfigured(
                f"{self.code} charges per {self.charges_in.label}, "
                f"not {consumption.unit.label}")
        if period.days < 1:
            raise TariffMisconfigured(f"{self.code}: a period has at least one day")

        charges = list(self._energy_charges(consumption, period, customer))
        charges.extend(self._standing_charges(period, customer))
        charges.extend(self._capacity_charges(consumption, period, customer))

        negative = [c for c in charges if c.amount.amount < 0]
        if negative:
            raise TariffMisconfigured(
                f"{self.code} produced a negative charge: {negative[0].code}")
        return charges

    @abstractmethod
    def _energy_charges(self, consumption: Quantity, period: BillingPeriod,
                        customer: Customer) -> Sequence[Charge]:
        """The charges levied on what was consumed."""

    def _standing_charges(self, period: BillingPeriod,
                          customer: Customer) -> Sequence[Charge]:
        """Charges levied for being connected. None by default."""
        return ()

    def _capacity_charges(self, consumption: Quantity, period: BillingPeriod,
                          customer: Customer) -> Sequence[Charge]:
        """Charges levied on contracted capacity. None by default."""
        return ()

    @abstractmethod
    def describe(self) -> list[str]:
        """The tariff structure in words, for the dashboard and the bill."""

    def __str__(self) -> str:
        return f"{self.code} - {self.name}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code!r})"
