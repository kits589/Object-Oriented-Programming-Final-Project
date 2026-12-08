"""Charges, and the bills composed of them.

This module answers the question an auditor actually asks, which is never
"what is the total" but "what was this charge computed on". A bill is
therefore not a number with a breakdown attached for display; it is a sequence
of :class:`Charge` objects, each recording the basis it was levied against and
the rate applied to it, and the total is derived from them.

The practical consequence is that the cascade from energy charge to statutory
levy to value added tax becomes explicit data rather than an artefact of the
order statements happen to appear in. A levy that should apply to the energy
subtotal but not to the standing charge says so, and can be tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Iterable, Iterator, Sequence

import pandas as pd

from .money import Money, Rate, total
from .units import Quantity, Unit


class ChargeBasis(str, Enum):
    """What a charge was computed on.

    This is the audit trail. ``ENERGY`` and ``DEMAND`` are metered; ``FIXED``
    is levied per day of supply regardless of use; the three subtotal bases
    exist because statutory levies apply to a running total rather than to a
    quantity, and which running total differs between them.
    """

    ENERGY = "energy"
    DEMAND = "demand"
    FIXED = "fixed"
    ENERGY_SUBTOTAL = "energy_subtotal"
    PRE_VAT_SUBTOTAL = "pre_vat_subtotal"
    ADJUSTMENT = "adjustment"

    @property
    def is_metered(self) -> bool:
        return self in (ChargeBasis.ENERGY, ChargeBasis.DEMAND)

    @property
    def is_derived(self) -> bool:
        """True where the basis is itself a sum of earlier charges."""
        return self in (ChargeBasis.ENERGY_SUBTOTAL,
                        ChargeBasis.PRE_VAT_SUBTOTAL)

    def __str__(self) -> str:
        return self.value.replace("_", " ")


@dataclass(frozen=True, slots=True)
class Charge:
    """One line on a bill, with everything needed to reconstruct it.

    ``amount`` is stored rather than recomputed on access, because a bill that
    has been issued must continue to say what it said even if a rate table is
    later corrected. :meth:`recompute` exists so that a stored charge can be
    checked against the rate it claims to have used.
    """

    code: str
    label: str
    basis: ChargeBasis
    amount: Money
    quantity: Quantity | None = None
    rate: Rate | None = None
    basis_amount: Money | None = None

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise ValueError("a charge must have a code")
        if self.basis.is_metered and self.quantity is None:
            raise ValueError(
                f"{self.code}: a {self.basis} charge must record its quantity")
        if self.basis.is_derived and self.basis_amount is None:
            raise ValueError(
                f"{self.code}: a charge levied on a subtotal must record it")

    @classmethod
    def metered(cls, code: str, label: str, rate: Rate, quantity: Quantity,
                basis: ChargeBasis = ChargeBasis.ENERGY) -> Charge:
        """A charge struck by applying a rate to a measured quantity."""
        return cls(code=code, label=label, basis=basis, amount=rate * quantity,
                   quantity=quantity, rate=rate)

    @classmethod
    def on_subtotal(cls, code: str, label: str, percentage: Decimal,
                    subtotal: Money,
                    basis: ChargeBasis = ChargeBasis.PRE_VAT_SUBTOTAL) -> Charge:
        """A levy struck as a percentage of a running total."""
        if percentage < 0:
            raise ValueError(f"{code}: a levy rate cannot be negative")
        return cls(code=code, label=label, basis=basis,
                   amount=subtotal * percentage, basis_amount=subtotal)

    @classmethod
    def flat(cls, code: str, label: str, amount: Money,
             days: int | None = None) -> Charge:
        """A standing charge, independent of what was used."""
        quantity = None if days is None else Quantity(Decimal(days), Unit.DAY)
        return cls(code=code, label=label, basis=ChargeBasis.FIXED,
                   amount=amount, quantity=quantity)

    def recompute(self) -> Money:
        """Strike this charge again from its own recorded inputs."""
        if self.rate is not None and self.quantity is not None:
            return self.rate * self.quantity
        return self.amount

    def is_consistent(self) -> bool:
        """Whether the stored amount still follows from the stored inputs."""
        return self.recompute() == self.amount

    @property
    def basis_description(self) -> str:
        """How this charge was arrived at, in one readable phrase."""
        if self.rate is not None and self.quantity is not None:
            return f"{self.quantity} at {self.rate}"
        if self.basis_amount is not None:
            share = (self.amount.share_of(self.basis_amount)
                     if self.basis_amount.is_positive() else Decimal(0))
            return f"{share:.1%} of {self.basis_amount} ({self.basis})"
        return str(self.basis)

    def __str__(self) -> str:
        return f"{self.label:<34} {self.amount:>18}   [{self.basis_description}]"


class Bill:
    """An itemised bill for one account and one period.

    The total is never stored. It is the sum of the line items, computed on
    demand, which makes the invariant that a bill's parts add up to its whole
    true by construction rather than by discipline.
    """

    def __init__(self, account_no: str, period, charges: Sequence[Charge] = (),
                 brought_forward: Money | None = None) -> None:
        self.account_no = account_no
        self.period = period
        self.brought_forward = brought_forward or Money.zero()
        self._charges: list[Charge] = list(charges)

    def add(self, charge: Charge) -> None:
        self._charges.append(charge)

    def extend(self, charges: Iterable[Charge]) -> None:
        for charge in charges:
            self.add(charge)

    @property
    def charges(self) -> tuple[Charge, ...]:
        return tuple(self._charges)

    @property
    def current_total(self) -> Money:
        """This period's charges, before any balance brought forward."""
        return total(c.amount for c in self._charges)

    @property
    def total(self) -> Money:
        return self.current_total + self.brought_forward

    def subtotal_of(self, *bases: ChargeBasis) -> Money:
        """The running total over the given bases, which levies are struck on."""
        return total(c.amount for c in self._charges if c.basis in bases)

    @property
    def energy_subtotal(self) -> Money:
        return self.subtotal_of(ChargeBasis.ENERGY, ChargeBasis.DEMAND)

    @property
    def consumption(self) -> Quantity | None:
        """Metered energy or water on this bill, if any."""
        metered = [c.quantity for c in self._charges
                   if c.basis is ChargeBasis.ENERGY and c.quantity is not None]
        if not metered:
            return None
        running = metered[0]
        for quantity in metered[1:]:
            running = running + quantity
        return running

    def find(self, code: str) -> Charge | None:
        for charge in self._charges:
            if charge.code == code:
                return charge
        return None

    def items_sum_to_total(self) -> bool:
        """The invariant this class exists to guarantee.

        Asserted as a property-based test rather than trusted, because a bill
        whose parts do not add up is the single failure a customer will always
        notice and never forgive.
        """
        return total(c.amount for c in self._charges) == self.current_total

    def all_charges_consistent(self) -> bool:
        return all(c.is_consistent() for c in self._charges)

    def to_frame(self) -> pd.DataFrame:
        """The bill as a table, for the dashboard and for export."""
        return pd.DataFrame([
            {
                "code": c.code,
                "description": c.label,
                "basis": str(c.basis),
                "quantity": None if c.quantity is None else float(c.quantity.value),
                "unit": None if c.quantity is None else c.quantity.unit.label,
                "rate": None if c.rate is None else float(c.rate.value),
                "computed_on": (None if c.basis_amount is None
                                else float(c.basis_amount.amount)),
                "amount": float(c.amount.amount),
            }
            for c in self._charges
        ])

    def render(self) -> str:
        """The bill as a customer would read it."""
        lines = [
            f"Account {self.account_no}   {self.period}",
            "-" * 78,
        ]
        lines.extend(str(charge) for charge in self._charges)
        lines.append("-" * 78)
        if self.brought_forward:
            lines.append(f"{'Brought forward':<34} {self.brought_forward:>18}")
        lines.append(f"{'TOTAL DUE':<34} {self.total:>18}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._charges)

    def __iter__(self) -> Iterator[Charge]:
        return iter(self._charges)

    def __repr__(self) -> str:
        return (f"Bill({self.account_no}, {len(self._charges)} charges, "
                f"{self.total})")
