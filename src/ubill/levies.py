"""Statutory levies, each applied to its own base, in a declared order.

This is where billing systems most often go quietly wrong. Value added tax
applies to the total including the rural electrification levy; the rural
electrification levy applies to the energy charges but not to the standing
charge; arrears recovery applies to neither because it is not a charge for
supply at all. Those are three different bases, and if the code expresses them
as "whatever the total happens to be at this line of the function", then the
bill is correct only for as long as nobody reorders the statements.

So a levy declares the basis it is struck on, the cascade resolves that basis
from the bill as it then stands, and the order is data rather than control
flow. Reordering the cascade changes the bill in a way a test can see.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import ClassVar, Sequence

from .charges import Bill, Charge, ChargeBasis
from .errors import TariffMisconfigured
from .money import Money
from .units import Quantity


class Levy(ABC):
    """A statutory charge struck on part of a bill.

    ``charge_for`` is a template method: it resolves the declared basis from
    the bill, declines when there is nothing to levy on, and delegates only
    the arithmetic. A subclass cannot accidentally levy on the wrong total,
    because it never sees the bill's other components.
    """

    code: ClassVar[str] = ""
    label: ClassVar[str] = ""
    basis: ClassVar[ChargeBasis] = ChargeBasis.PRE_VAT_SUBTOTAL

    def __init__(self) -> None:
        if not self.code:
            raise TariffMisconfigured(
                f"{type(self).__name__} must declare a levy code")

    def base_amount(self, bill: Bill) -> Money:
        """The amount this levy is struck on, from the bill as it stands."""
        if self.basis is ChargeBasis.ENERGY_SUBTOTAL:
            return bill.energy_subtotal
        if self.basis is ChargeBasis.PRE_VAT_SUBTOTAL:
            return bill.current_total
        raise TariffMisconfigured(
            f"{self.code}: {self.basis} is not a basis a levy can use")

    def charge_for(self, bill: Bill) -> Charge | None:
        base = self.base_amount(bill)
        if not base.is_positive():
            return None
        charge = self._charge(base, bill)
        if charge is not None and charge.amount.amount < 0:
            raise TariffMisconfigured(f"{self.code} produced a negative levy")
        return charge

    @abstractmethod
    def _charge(self, base: Money, bill: Bill) -> Charge | None:
        """Strike the levy against the resolved base."""

    @abstractmethod
    def describe(self) -> str:
        """One line for the dashboard and the tariff sheet."""

    def __str__(self) -> str:
        return f"{self.code} - {self.label}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(basis={self.basis.value})"


class PercentageLevy(Levy):
    """A levy expressed as a percentage of its base.

    Three of the four concrete levies are of this shape, so the arithmetic
    lives here once and they differ only in their rate, basis and label.
    """

    def __init__(self, percentage: Decimal | str) -> None:
        super().__init__()
        self.percentage = Decimal(str(percentage))
        if self.percentage < 0:
            raise TariffMisconfigured(f"{self.code}: a levy cannot be negative")
        if self.percentage >= 1:
            raise TariffMisconfigured(
                f"{self.code}: {self.percentage} is a multiplier, not a rate")

    def _charge(self, base: Money, bill: Bill) -> Charge | None:
        if self.percentage == 0:
            return None
        return Charge.on_subtotal(self.code, self.label, self.percentage,
                                  base, basis=self.basis)

    def describe(self) -> str:
        return f"{self.label}: {self.percentage:.2%} of the {self.basis}"


class RuralElectrificationLevy(PercentageLevy):
    """Funds extension of the network, struck on energy charges only.

    Deliberately not on the standing charge: the levy is on consumption, and
    a customer who used nothing this month should not contribute to it.
    """

    code = "REL"
    label = "Rural electrification levy"
    basis = ChargeBasis.ENERGY_SUBTOTAL

    def __init__(self, percentage: Decimal | str = "0.05") -> None:
        super().__init__(percentage)


class ValueAddedTax(PercentageLevy):
    """VAT, struck on everything that has gone before it.

    Its position at the end of the cascade is the reason the cascade is
    ordered: VAT applies to the rural electrification levy, so it has to be
    struck after it.
    """

    code = "VAT"
    label = "Value added tax"
    basis = ChargeBasis.PRE_VAT_SUBTOTAL

    def __init__(self, percentage: Decimal | str = "0.18") -> None:
        super().__init__(percentage)


class ExciseDuty(PercentageLevy):
    """Duty on the energy element, where the supply class attracts it."""

    code = "EXC"
    label = "Excise duty"
    basis = ChargeBasis.ENERGY_SUBTOTAL

    def __init__(self, percentage: Decimal | str = "0.0") -> None:
        super().__init__(percentage)


class ArrearsRecovery(Levy):
    """Recovers an outstanding balance in instalments.

    Not a percentage levy, and not struck on any subtotal: the amount depends
    on the customer's arrears, not on this month's consumption. It is in the
    cascade because it belongs on the bill, and it declares an adjustment
    basis so that no later levy taxes it.
    """

    code = "ARR"
    label = "Arrears recovery"
    basis = ChargeBasis.PRE_VAT_SUBTOTAL

    def __init__(self, outstanding: Money, instalments: int = 3) -> None:
        super().__init__()
        if instalments < 1:
            raise TariffMisconfigured("ARR: there is at least one instalment")
        if outstanding.amount < 0:
            raise TariffMisconfigured("ARR: arrears cannot be negative")
        self.outstanding = outstanding
        self.instalments = instalments

    def _charge(self, base: Money, bill: Bill) -> Charge | None:
        if not self.outstanding.is_positive():
            return None
        instalment = Money(self.outstanding.amount / self.instalments)
        return Charge(code=self.code, label=self.label,
                      basis=ChargeBasis.ADJUSTMENT, amount=instalment)

    def describe(self) -> str:
        return (f"{self.label}: {self.outstanding} recovered over "
                f"{self.instalments} periods")


class LevyCascade:
    """Applies levies to a bill in order, each on its own resolved base.

    The order is the data. Each levy sees the bill as the levies before it
    have left it, which is what makes the cascade from energy charge to
    statutory levy to value added tax explicit and independently testable
    rather than an artefact of execution order.
    """

    def __init__(self, levies: Sequence[Levy]) -> None:
        codes = [levy.code for levy in levies]
        duplicates = {code for code in codes if codes.count(code) > 1}
        if duplicates:
            raise TariffMisconfigured(f"duplicate levy codes: {sorted(duplicates)}")
        self.levies = list(levies)

    def apply(self, bill: Bill) -> list[Charge]:
        """Strike every levy against ``bill``, adding each as it is struck."""
        struck: list[Charge] = []
        for levy in self.levies:
            charge = levy.charge_for(bill)
            if charge is None:
                continue
            bill.add(charge)
            struck.append(charge)
        return struck

    def describe(self) -> list[str]:
        return [levy.describe() for levy in self.levies]

    def with_arrears(self, outstanding: Money,
                     instalments: int = 3) -> LevyCascade:
        """A copy of this cascade with arrears recovery inserted before VAT.

        Returned rather than mutated, because a cascade is shared across a
        whole billing run and one customer's arrears are not everyone's.
        """
        if not outstanding.is_positive():
            return self
        recovery = ArrearsRecovery(outstanding, instalments)
        before_vat = [l for l in self.levies if l.code != ValueAddedTax.code]
        vat = [l for l in self.levies if l.code == ValueAddedTax.code]
        return LevyCascade([*before_vat, recovery, *vat])

    def __len__(self) -> int:
        return len(self.levies)

    def __iter__(self):
        return iter(self.levies)

    def __repr__(self) -> str:
        return f"LevyCascade({' -> '.join(l.code for l in self.levies)})"


def statutory_cascade() -> LevyCascade:
    """The standard order: energy levies first, then tax on the lot."""
    return LevyCascade([
        RuralElectrificationLevy(),
        ExciseDuty(),
        ValueAddedTax(),
    ])
