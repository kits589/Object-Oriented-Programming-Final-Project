"""The four tariff structures.

Each one implements the same contract and differs only in what it does with
the consumption it is given. The rates are indicative of a published East
African electricity tariff — a subsidised lifeline block for domestic
customers, a flat rate with a standing charge for commercial, energy plus
demand and a power-factor penalty for industrial, and a single vend rate for
prepaid — and they are held in the classes rather than hard-coded in the
billing run so that a tariff revision is a change to one file.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from ..charges import Charge, ChargeBasis
from ..domain import BillingPeriod, Customer, CustomerClass
from ..errors import TariffMisconfigured
from ..money import Money, Rate
from ..units import Quantity, Unit
from .base import Band, BandedSchedule, Tariff


class DomesticTariff(Tariff):
    """Stepped domestic supply with a subsidised lifeline block.

    The lifeline exists so that a household using very little pays very
    little, which means the first block is priced below cost and the blocks
    above it carry the difference. Representing that as three bands rather
    than as an average rate is the whole point: the subsidy is visible on the
    bill and can be reported on.
    """

    code = "DOM-01"
    name = "Domestic supply"
    serves = CustomerClass.DOMESTIC

    def __init__(self, lifeline_units: int = 15,
                 lifeline_rate: str = "250.00",
                 standard_rate: str = "796.70",
                 upper_rate: str = "884.80",
                 upper_threshold: int = 80,
                 service_charge: int = 3_360) -> None:
        super().__init__()
        if lifeline_units < 1:
            raise TariffMisconfigured("DOM-01: the lifeline block must be positive")
        if upper_threshold <= lifeline_units:
            raise TariffMisconfigured(
                "DOM-01: the upper band must start above the lifeline block")
        self.schedule = BandedSchedule([
            Band(f"Energy: lifeline, first {lifeline_units} kWh",
                 Rate.per_kwh(lifeline_rate),
                 Quantity.kwh(lifeline_units)),
            Band(f"Energy: {lifeline_units + 1} to {upper_threshold} kWh",
                 Rate.per_kwh(standard_rate),
                 Quantity.kwh(upper_threshold)),
            Band(f"Energy: above {upper_threshold} kWh",
                 Rate.per_kwh(upper_rate)),
        ])
        self.service_charge = Money(service_charge)

    def _energy_charges(self, consumption, period, customer) -> Sequence[Charge]:
        return self.schedule.charges(consumption)

    def _standing_charges(self, period, customer) -> Sequence[Charge]:
        if self.service_charge.is_zero():
            return ()
        return (Charge.flat("SC", "Service charge", self.service_charge,
                            days=period.days),)

    def describe(self) -> list[str]:
        return self.schedule.describe() + [
            f"Service charge {self.service_charge} per billing period"]


class CommercialTariff(Tariff):
    """Flat-rate commercial supply with a standing charge.

    No bands: a small business has no claim on a lifeline subsidy, and a flat
    rate is what makes a commercial bill predictable enough to budget against.
    """

    code = "COM-01"
    name = "Commercial supply"
    serves = CustomerClass.COMMERCIAL

    def __init__(self, energy_rate: str = "640.90",
                 service_charge: int = 18_600,
                 off_peak_rate: str | None = None) -> None:
        super().__init__()
        self.energy_rate = Rate.per_kwh(energy_rate)
        self.service_charge = Money(service_charge)
        self.off_peak_rate = (None if off_peak_rate is None
                              else Rate.per_kwh(off_peak_rate))
        if self.off_peak_rate is not None \
                and self.off_peak_rate.value > self.energy_rate.value:
            raise TariffMisconfigured(
                "COM-01: an off-peak rate above the standard rate is not off-peak")

    def _energy_charges(self, consumption, period, customer) -> Sequence[Charge]:
        return (Charge.metered("EN1", "Energy charge", self.energy_rate,
                               consumption),)

    def _standing_charges(self, period, customer) -> Sequence[Charge]:
        return (Charge.flat("SC", "Service charge", self.service_charge,
                            days=period.days),)

    def describe(self) -> list[str]:
        lines = [f"Energy at {self.energy_rate}",
                 f"Service charge {self.service_charge} per billing period"]
        if self.off_peak_rate is not None:
            lines.append(f"Off-peak energy at {self.off_peak_rate}")
        return lines


class IndustrialTariff(Tariff):
    """Energy, contracted demand and a penalty for poor power factor.

    An industrial customer is charged twice over: for the energy it consumed
    and for the capacity the network had to hold available whether it used it
    or not. The power-factor penalty is the third element — a load drawing
    reactive power makes the network carry current that does no work, and the
    penalty is what makes correcting it worthwhile.
    """

    code = "IND-01"
    name = "Industrial supply"
    serves = CustomerClass.INDUSTRIAL

    #: Below this power factor the penalty applies. The figure is the one
    #: most published tariffs use.
    PENALTY_THRESHOLD = Decimal("0.90")

    def __init__(self, energy_rate: str = "408.50",
                 demand_rate: str = "17_200",
                 service_charge: int = 123_000,
                 penalty_percentage: str = "0.015") -> None:
        super().__init__()
        self.energy_rate = Rate.per_kwh(energy_rate)
        self.demand_rate = Rate(Decimal(demand_rate.replace("_", "")), Unit.KVA)
        self.service_charge = Money(service_charge)
        self.penalty_percentage = Decimal(penalty_percentage)
        if self.penalty_percentage < 0:
            raise TariffMisconfigured("IND-01: the penalty cannot be negative")

    def _energy_charges(self, consumption, period, customer) -> Sequence[Charge]:
        return (Charge.metered("EN1", "Energy charge", self.energy_rate,
                               consumption),)

    def _standing_charges(self, period, customer) -> Sequence[Charge]:
        return (Charge.flat("SC", "Service charge", self.service_charge,
                            days=period.days),)

    def _capacity_charges(self, consumption, period,
                          customer) -> Sequence[Charge]:
        if customer.contracted_demand is None:
            raise TariffMisconfigured(
                f"{customer.account_no}: an industrial supply must have a "
                "contracted demand")
        return (Charge.metered("DM", "Demand charge", self.demand_rate,
                               customer.contracted_demand,
                               basis=ChargeBasis.DEMAND),)

    def power_factor_penalty(self, bill_energy_subtotal: Money,
                             power_factor: Decimal) -> Charge | None:
        """The penalty, if the measured power factor warrants one.

        Taken separately from ``charges_for`` because it is levied on the
        energy subtotal, which does not exist until the energy charges have
        been struck.
        """
        if power_factor <= 0 or power_factor > 1:
            raise TariffMisconfigured(
                f"a power factor of {power_factor} is not physical")
        if power_factor >= self.PENALTY_THRESHOLD:
            return None
        shortfall = self.PENALTY_THRESHOLD - power_factor
        # Charged per whole point of shortfall below the threshold.
        points = (shortfall * 100).to_integral_value()
        return Charge.on_subtotal(
            "PF", f"Power factor penalty (pf {power_factor:.2f})",
            self.penalty_percentage * points, bill_energy_subtotal,
            basis=ChargeBasis.ENERGY_SUBTOTAL)

    def describe(self) -> list[str]:
        return [
            f"Energy at {self.energy_rate}",
            f"Demand at {self.demand_rate} on contracted capacity",
            f"Service charge {self.service_charge} per billing period",
            f"Power factor penalty of {self.penalty_percentage:.1%} of the "
            f"energy subtotal per point below {self.PENALTY_THRESHOLD}",
        ]


class PrepaidTariff(Tariff):
    """Vend-based supply: one rate, no standing charge, levies at purchase.

    A prepaid customer pays before consuming, so there is nothing to bill in
    arrears and no standing charge to recover. What the class still needs is a
    way to compute the units a payment buys, which is the question a vending
    terminal asks and the inverse of what every other tariff here does.
    """

    code = "PRE-01"
    name = "Prepaid supply"
    serves = CustomerClass.PREPAID

    def __init__(self, vend_rate: str = "796.70",
                 arrears_recovery: str = "0.00") -> None:
        super().__init__()
        self.vend_rate = Rate.per_kwh(vend_rate)
        self.arrears_recovery = Decimal(arrears_recovery)
        if not Decimal(0) <= self.arrears_recovery < Decimal(1):
            raise TariffMisconfigured(
                "PRE-01: arrears recovery must be a proportion below one")

    def _energy_charges(self, consumption, period, customer) -> Sequence[Charge]:
        return (Charge.metered("EN1", "Prepaid energy", self.vend_rate,
                               consumption),)

    def units_for(self, payment: Money) -> Quantity:
        """How many units a payment buys, after any arrears recovery.

        The inverse of striking a charge, and the only place in the system
        where money is divided by a rate rather than multiplied by one.
        """
        if not payment.is_positive():
            raise TariffMisconfigured("a vend must be for a positive amount")
        available = payment * (Decimal(1) - self.arrears_recovery)
        return Quantity(available.amount / self.vend_rate.value, Unit.KWH)

    def describe(self) -> list[str]:
        lines = [f"Energy at {self.vend_rate}, paid in advance",
                 "No service charge"]
        if self.arrears_recovery > 0:
            lines.append(
                f"{self.arrears_recovery:.0%} of each vend recovers arrears")
        return lines
