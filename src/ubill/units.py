"""Quantities with units, and the rates that convert them into money.

A utility bill multiplies things that are not interchangeable. Energy is
charged per kilowatt-hour, demand per kilovolt-ampere, a standing charge per
day, and water per cubic metre. Holding all of those as bare numbers makes it
possible to multiply a demand rate by an energy quantity and get a figure that
is wrong in a way no test on the total would reveal, because the total would
still balance.

So a quantity carries its unit, a rate carries the unit it applies to, and
multiplying them checks that the two agree. The mistake becomes impossible
rather than merely unlikely.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum


class Unit(str, Enum):
    """The units a tariff can charge against."""

    KWH = "kWh"
    CUBIC_METRE = "m3"
    KVA = "kVA"
    DAY = "day"
    MONTH = "month"
    ITEM = "item"

    @property
    def is_metered(self) -> bool:
        """True for units read off a meter rather than counted off a calendar."""
        return self in (Unit.KWH, Unit.CUBIC_METRE, Unit.KVA)

    @property
    def label(self) -> str:
        return {
            Unit.KWH: "kWh",
            Unit.CUBIC_METRE: "m³",
            Unit.KVA: "kVA",
            Unit.DAY: "days",
            Unit.MONTH: "months",
            Unit.ITEM: "items",
        }[self]

    def __str__(self) -> str:
        return self.label


class UnitMismatch(Exception):
    """Raised when quantities or rates of different units are combined."""

    def __init__(self, left: Unit, right: Unit, operation: str = "combine") -> None:
        super().__init__(f"cannot {operation} {left.label} with {right.label}")
        self.left, self.right = left, right


@dataclass(frozen=True, order=False, slots=True)
class Quantity:
    """An amount of something measurable, with its unit attached.

    Consumption is never negative: a meter that appears to have gone backwards
    has either rolled over or been tampered with, and both are handled where
    readings are turned into consumption rather than hidden by a negative
    quantity flowing downstream.
    """

    value: Decimal
    unit: Unit

    def __post_init__(self) -> None:
        if isinstance(self.value, float):
            raise TypeError(
                "Quantity refuses float input; pass an int, a str or a Decimal"
            )
        try:
            value = Decimal(self.value)
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError(f"{self.value!r} is not a valid quantity") from exc
        if not value.is_finite():
            raise ValueError("a quantity must be finite")
        if value < 0:
            raise ValueError(f"a quantity cannot be negative (got {value})")
        object.__setattr__(self, "value", value)
        if not isinstance(self.unit, Unit):
            object.__setattr__(self, "unit", Unit(self.unit))

    # ----- construction ------------------------------------------------
    @classmethod
    def zero(cls, unit: Unit) -> Quantity:
        return cls(Decimal(0), unit)

    @classmethod
    def kwh(cls, value) -> Quantity:
        return cls(Decimal(str(value)) if not isinstance(value, Decimal) else value,
                   Unit.KWH)

    @classmethod
    def days(cls, value: int) -> Quantity:
        return cls(Decimal(int(value)), Unit.DAY)

    # ----- arithmetic --------------------------------------------------
    def _check(self, other: Quantity, operation: str) -> None:
        if not isinstance(other, Quantity):
            raise TypeError(f"expected Quantity, got {type(other).__name__}")
        if other.unit is not self.unit:
            raise UnitMismatch(self.unit, other.unit, operation)

    def __add__(self, other: Quantity) -> Quantity:
        self._check(other, "add")
        return Quantity(self.value + other.value, self.unit)

    def __radd__(self, other) -> Quantity:
        if other == 0:
            return self
        return NotImplemented

    def __sub__(self, other: Quantity) -> Quantity:
        """Subtract, clamping at zero.

        Two readings can only differ by a non-negative consumption. Where the
        difference would be negative the register has rolled over or been
        interfered with, and :class:`~ubill.domain.ReadingRegister` decides
        which; it is not this class's business to invent a negative.
        """
        self._check(other, "subtract")
        return Quantity(max(Decimal(0), self.value - other.value), self.unit)

    def __mul__(self, factor: int | Decimal) -> Quantity:
        if isinstance(factor, float):
            raise TypeError("scale a Quantity by an int or Decimal, not a float")
        if not isinstance(factor, (int, Decimal)):
            return NotImplemented
        return Quantity(self.value * Decimal(factor), self.unit)

    __rmul__ = __mul__

    def __truediv__(self, divisor: int | Decimal) -> Quantity:
        if isinstance(divisor, float):
            raise TypeError("divide a Quantity by an int or Decimal, not a float")
        if Decimal(divisor) == 0:
            raise ZeroDivisionError("cannot divide a quantity by zero")
        return Quantity(self.value / Decimal(divisor), self.unit)

    def ratio_to(self, other: Quantity) -> Decimal:
        self._check(other, "compare")
        if other.value == 0:
            raise ZeroDivisionError("cannot take a ratio to a zero quantity")
        return self.value / other.value

    def clipped_to(self, ceiling: Quantity) -> Quantity:
        """The part of this quantity that falls at or below ``ceiling``."""
        self._check(ceiling, "clip")
        return Quantity(min(self.value, ceiling.value), self.unit)

    # ----- comparison and display --------------------------------------
    def __lt__(self, other: Quantity) -> bool:
        self._check(other, "compare")
        return self.value < other.value

    def __le__(self, other: Quantity) -> bool:
        self._check(other, "compare")
        return self.value <= other.value

    def __gt__(self, other: Quantity) -> bool:
        self._check(other, "compare")
        return self.value > other.value

    def __ge__(self, other: Quantity) -> bool:
        self._check(other, "compare")
        return self.value >= other.value

    def __bool__(self) -> bool:
        return self.value != 0

    def is_zero(self) -> bool:
        return self.value == 0

    def __str__(self) -> str:
        places = 0 if self.unit in (Unit.DAY, Unit.MONTH, Unit.ITEM) else 2
        return f"{self.value:,.{places}f} {self.unit.label}"

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)

    def __repr__(self) -> str:
        return f"Quantity('{self.value}', {self.unit.name})"
