"""Currency amounts and the rates that produce them.

Tariffs are published to several decimal places — an energy rate of UGX 250.60
per kilowatt-hour is normal — while the bill that results is rounded to whole
shillings. Keeping the rate exact and rounding only when a charge is struck is
the difference between a bill whose line items add up and one that is out by a
shilling for reasons nobody can reconstruct.

So :class:`Money` quantises to whole shillings at construction, and
:class:`Rate` does not quantise at all. Rounding happens once, where a rate
meets a quantity.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Iterable, Sequence

from .units import Quantity, Unit, UnitMismatch

CURRENCY = "UGX"

#: Shillings have no minor unit in practice, so a struck charge is a whole
#: number. Rates keep their published precision until that point.
MONEY_EXPONENT = Decimal("1")


@dataclass(frozen=True, order=True, slots=True)
class Money:
    """An exact amount in Ugandan shillings.

    Ordering is derived rather than written, because a dataclass with one
    comparable field orders correctly on it, and the fewer comparison methods
    there are to get wrong the better.
    """

    amount: Decimal

    def __post_init__(self) -> None:
        if isinstance(self.amount, float):
            raise TypeError(
                "Money refuses float input; pass an int, a str or a Decimal"
            )
        try:
            value = Decimal(self.amount)
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError(f"{self.amount!r} is not a valid amount") from exc
        if not value.is_finite():
            raise ValueError("an amount must be finite")
        object.__setattr__(self, "amount",
                           value.quantize(MONEY_EXPONENT, ROUND_HALF_UP))

    # ----- construction ------------------------------------------------
    @classmethod
    def zero(cls) -> Money:
        return cls(Decimal(0))

    @classmethod
    def parse(cls, text: str) -> Money:
        cleaned = str(text).strip().replace(",", "").replace(CURRENCY, "").strip()
        if not cleaned:
            raise ValueError(f"{text!r} contains no amount")
        return cls(cleaned)

    # ----- arithmetic --------------------------------------------------
    def __add__(self, other: Money) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        return Money(self.amount + other.amount)

    def __radd__(self, other) -> Money:
        if other == 0:
            return self
        return NotImplemented

    def __sub__(self, other: Money) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        return Money(self.amount - other.amount)

    def __neg__(self) -> Money:
        return Money(-self.amount)

    def __abs__(self) -> Money:
        return Money(abs(self.amount))

    def __mul__(self, factor: int | Decimal) -> Money:
        if isinstance(factor, float):
            raise TypeError("multiply Money by an int or Decimal, not a float")
        if not isinstance(factor, (int, Decimal)):
            return NotImplemented
        return Money(self.amount * Decimal(factor))

    __rmul__ = __mul__

    def share_of(self, other: Money) -> Decimal:
        if other.amount == 0:
            raise ZeroDivisionError("cannot take a share of zero")
        return self.amount / other.amount

    def is_zero(self) -> bool:
        return self.amount == 0

    def is_positive(self) -> bool:
        return self.amount > 0

    def __bool__(self) -> bool:
        return self.amount != 0

    def __str__(self) -> str:
        return f"{CURRENCY} {self.amount:,.0f}"

    def __format__(self, spec: str) -> str:
        """Apply alignment and width to the rendered amount.

        Without this, ``f"{amount:>18}"`` raises: a dataclass inherits
        ``object.__format__``, which accepts no format spec. Bills are laid
        out in columns, so the alignment has to work.
        """
        return format(str(self), spec)

    def __repr__(self) -> str:
        return f"Money('{self.amount}')"


@dataclass(frozen=True, slots=True)
class Rate:
    """A published tariff rate: money per unit of something.

    The unit is part of the rate, so applying an energy rate to a demand
    quantity raises rather than producing a plausible wrong number.
    """

    value: Decimal
    unit: Unit

    def __post_init__(self) -> None:
        if isinstance(self.value, float):
            raise TypeError("Rate refuses float input; pass a str or Decimal")
        try:
            value = Decimal(self.value)
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise ValueError(f"{self.value!r} is not a valid rate") from exc
        if not value.is_finite():
            raise ValueError("a rate must be finite")
        if value < 0:
            raise ValueError(f"a tariff rate cannot be negative (got {value})")
        object.__setattr__(self, "value", value)
        if not isinstance(self.unit, Unit):
            object.__setattr__(self, "unit", Unit(self.unit))

    @classmethod
    def per_kwh(cls, value) -> Rate:
        return cls(Decimal(str(value)), Unit.KWH)

    @classmethod
    def per_day(cls, value) -> Rate:
        return cls(Decimal(str(value)), Unit.DAY)

    def __mul__(self, quantity: Quantity) -> Money:
        """Strike a charge. This is the one place rounding happens."""
        if not isinstance(quantity, Quantity):
            return NotImplemented
        if quantity.unit is not self.unit:
            raise UnitMismatch(self.unit, quantity.unit, "charge")
        return Money(self.value * quantity.value)

    __rmul__ = __mul__

    def scaled(self, factor: Decimal) -> Rate:
        """A rate adjusted by a factor, for an indexation or a surcharge."""
        if isinstance(factor, float):
            raise TypeError("scale a Rate by a Decimal, not a float")
        return Rate(self.value * Decimal(factor), self.unit)

    def is_zero(self) -> bool:
        return self.value == 0

    def __str__(self) -> str:
        return f"{CURRENCY} {self.value:,.2f}/{self.unit.label}"

    def __repr__(self) -> str:
        return f"Rate('{self.value}', {self.unit.name})"


def total(amounts: Iterable[Money]) -> Money:
    """Sum amounts, returning a typed zero for an empty sequence."""
    running = Money.zero()
    for amount in amounts:
        running = running + amount
    return running


def apportion(amount: Money, weights: Sequence[int]) -> list[Money]:
    """Split an amount across weights so the parts sum back to the whole.

    Used where one figure has to be divided between periods or accounts
    without the division quietly losing or inventing a shilling.
    """
    if not weights:
        raise ValueError("apportion needs at least one weight")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")
    divisor = sum(weights)
    if divisor == 0:
        raise ValueError("weights must not all be zero")
    units = int(amount.amount)
    shares = [units * w // divisor for w in weights]
    remainder = units - sum(shares)
    step = 1 if remainder >= 0 else -1
    for i in range(abs(remainder)):
        shares[i % len(shares)] += step
    return [Money(Decimal(s)) for s in shares]
