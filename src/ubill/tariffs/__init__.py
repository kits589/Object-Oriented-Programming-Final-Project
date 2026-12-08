"""The tariff book.

:func:`standard_book` is the only place that needs to know which tariffs
exist. A billing run asks it for the tariff serving a customer's class and
never names a concrete class, so adding a fifth structure — a time-of-use
tariff, say — means writing a class and adding one line here.
"""
from __future__ import annotations

from ..domain import CustomerClass
from ..errors import TariffError
from .base import Band, BandedSchedule, Tariff
from .schedules import (CommercialTariff, DomesticTariff, IndustrialTariff,
                        PrepaidTariff)

__all__ = [
    "Tariff", "Band", "BandedSchedule", "DomesticTariff", "CommercialTariff",
    "IndustrialTariff", "PrepaidTariff", "TariffBook", "standard_book",
]


class TariffBook:
    """Maps a customer class to the tariff that serves it."""

    def __init__(self, tariffs: list[Tariff]) -> None:
        if not tariffs:
            raise TariffError("a tariff book needs at least one tariff")
        self._by_class: dict[CustomerClass, Tariff] = {}
        for tariff in tariffs:
            if tariff.serves in self._by_class:
                raise TariffError(
                    f"two tariffs both serve {tariff.serves}: "
                    f"{self._by_class[tariff.serves].code} and {tariff.code}")
            self._by_class[tariff.serves] = tariff

    def for_class(self, customer_class: CustomerClass) -> Tariff:
        try:
            return self._by_class[customer_class]
        except KeyError:
            raise TariffError(
                f"no tariff serves {customer_class} customers") from None

    def for_customer(self, customer) -> Tariff:
        return self.for_class(customer.customer_class)

    def covers(self, customer_class: CustomerClass) -> bool:
        return customer_class in self._by_class

    @property
    def tariffs(self) -> tuple[Tariff, ...]:
        return tuple(self._by_class.values())

    def describe(self) -> dict[str, list[str]]:
        return {t.code: t.describe() for t in self._by_class.values()}

    def __len__(self) -> int:
        return len(self._by_class)

    def __iter__(self):
        return iter(self._by_class.values())

    def __repr__(self) -> str:
        return f"TariffBook({', '.join(t.code for t in self._by_class.values())})"


def standard_book() -> TariffBook:
    """The four published structures, at their stock rates."""
    return TariffBook([
        DomesticTariff(),
        CommercialTariff(),
        IndustrialTariff(),
        PrepaidTariff(),
    ])
