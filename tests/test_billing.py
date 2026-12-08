"""Charges, bills, tariffs, levies and the run that puts them together.

The property-based tests at the end assert the two invariants the billing
half of the system rests on: that a bill's line items always sum exactly to
its total, and that no tariff can produce a negative charge.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ubill.billing import BillingRun
from ubill.charges import Bill, Charge, ChargeBasis
from ubill.domain import (BillingPeriod, Customer, CustomerBook, CustomerClass,
                          Meter, MeterReading)
from ubill.errors import (CustomerClassMismatch, MeterNotRead,
                          TariffMisconfigured, UnknownBand)
from ubill.levies import (ArrearsRecovery, ExciseDuty, LevyCascade,
                          RuralElectrificationLevy, ValueAddedTax,
                          statutory_cascade)
from ubill.money import Money, Rate, total
from ubill.tariffs import (Band, BandedSchedule, CommercialTariff,
                           DomesticTariff, IndustrialTariff, PrepaidTariff,
                           TariffBook, standard_book)
from ubill.units import Quantity, Unit

consumptions = st.integers(min_value=0, max_value=50_000)


class TestCharge:
    def test_a_metered_charge_records_its_inputs(self):
        charge = Charge.metered("EN", "Energy", Rate.per_kwh("250"),
                                Quantity.kwh(10))
        assert charge.amount == Money(2_500)
        assert charge.quantity == Quantity.kwh(10)
        assert charge.is_consistent()

    def test_a_metered_charge_must_record_a_quantity(self):
        with pytest.raises(ValueError, match="must record its quantity"):
            Charge("EN", "Energy", ChargeBasis.ENERGY, Money(100))

    def test_a_levy_must_record_what_it_was_levied_on(self):
        with pytest.raises(ValueError, match="must record"):
            Charge("VAT", "VAT", ChargeBasis.PRE_VAT_SUBTOTAL, Money(100))

    def test_a_levy_records_its_base(self):
        charge = Charge.on_subtotal("VAT", "VAT", Decimal("0.18"), Money(1_000))
        assert charge.basis_amount == Money(1_000)
        assert charge.amount == Money(180)

    def test_a_negative_levy_rate_is_rejected(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            Charge.on_subtotal("X", "X", Decimal("-0.1"), Money(1_000))

    def test_the_basis_description_reconstructs_the_charge(self):
        charge = Charge.metered("EN", "Energy", Rate.per_kwh("250"),
                                Quantity.kwh(10))
        assert "250" in charge.basis_description
        assert "10" in charge.basis_description

    def test_a_stored_charge_keeps_its_amount(self):
        """An issued bill must keep saying what it said."""
        charge = Charge.metered("EN", "Energy", Rate.per_kwh("250"),
                                Quantity.kwh(10))
        assert charge.recompute() == charge.amount


class TestBill:
    def _bill(self):
        bill = Bill("AB-000001",
                    BillingPeriod(date(2026, 1, 1), date(2026, 1, 31)))
        bill.add(Charge.metered("EN", "Energy", Rate.per_kwh("250"),
                                Quantity.kwh(100)))
        bill.add(Charge.flat("SC", "Service charge", Money(3_360), days=31))
        return bill

    def test_total_is_derived_from_the_items(self):
        assert self._bill().current_total == Money(28_360)

    def test_items_sum_to_total(self):
        assert self._bill().items_sum_to_total()

    def test_energy_subtotal_excludes_the_standing_charge(self):
        assert self._bill().energy_subtotal == Money(25_000)

    def test_brought_forward_is_added_to_the_total(self):
        bill = self._bill()
        bill.brought_forward = Money(5_000)
        assert bill.total == bill.current_total + Money(5_000)

    def test_consumption_sums_the_metered_lines(self):
        bill = self._bill()
        bill.add(Charge.metered("EN2", "More energy", Rate.per_kwh("300"),
                                Quantity.kwh(50)))
        assert bill.consumption == Quantity.kwh(150)

    def test_find_locates_a_charge(self):
        assert self._bill().find("SC") is not None
        assert self._bill().find("NOPE") is None

    def test_frame_has_a_row_per_charge(self):
        assert len(self._bill().to_frame()) == 2

    def test_render_shows_the_basis(self):
        assert "at UGX" in self._bill().render()


class TestBandedSchedule:
    def _schedule(self):
        return BandedSchedule([
            Band("first 15", Rate.per_kwh("250"), Quantity.kwh(15)),
            Band("16 to 80", Rate.per_kwh("796.70"), Quantity.kwh(80)),
            Band("above 80", Rate.per_kwh("884.80")),
        ])

    def test_splits_across_the_bands(self):
        split = self._schedule().split(Quantity.kwh(230))
        assert [q.value for _, q in split] == [Decimal(15), Decimal(65),
                                               Decimal(150)]

    def test_a_small_quantity_reaches_only_the_first_band(self):
        split = self._schedule().split(Quantity.kwh(10))
        assert len(split) == 1 and split[0][1] == Quantity.kwh(10)

    def test_the_split_conserves_the_quantity(self):
        split = self._schedule().split(Quantity.kwh(230))
        assert sum((q for _, q in split), Quantity.zero(Unit.KWH)) \
               == Quantity.kwh(230)

    def test_zero_consumption_produces_a_zero_charge_not_an_error(self):
        charges = self._schedule().charges(Quantity.kwh(0))
        assert total(c.amount for c in charges) == Money.zero()

    def test_a_schedule_must_end_open_ended(self):
        with pytest.raises(TariffMisconfigured, match="open-ended"):
            BandedSchedule([Band("a", Rate.per_kwh("1"), Quantity.kwh(10))])

    def test_ceilings_must_increase(self):
        with pytest.raises(TariffMisconfigured, match="increasing"):
            BandedSchedule([
                Band("a", Rate.per_kwh("1"), Quantity.kwh(80)),
                Band("b", Rate.per_kwh("2"), Quantity.kwh(15)),
                Band("c", Rate.per_kwh("3")),
            ])

    def test_a_schedule_cannot_mix_units(self):
        with pytest.raises(TariffMisconfigured, match="mix units"):
            BandedSchedule([
                Band("a", Rate.per_kwh("1"), Quantity.kwh(10)),
                Band("b", Rate(Decimal(2), Unit.KVA)),
            ])

    def test_the_wrong_unit_is_refused(self):
        with pytest.raises(UnknownBand, match="charges per"):
            self._schedule().split(Quantity(Decimal(5), Unit.KVA))


class TestTariffs:
    def test_the_book_serves_every_class(self):
        book = standard_book()
        for customer_class in CustomerClass:
            assert book.covers(customer_class)

    def test_two_tariffs_cannot_serve_one_class(self):
        with pytest.raises(Exception, match="both serve"):
            TariffBook([DomesticTariff(), DomesticTariff()])

    def test_a_tariff_refuses_the_wrong_class(self, commercial):
        with pytest.raises(CustomerClassMismatch, match="serves domestic"):
            DomesticTariff().charges_for(Quantity.kwh(100),
                                         BillingPeriod(date(2026, 1, 1),
                                                       date(2026, 1, 31)),
                                         commercial)

    def test_a_tariff_refuses_the_wrong_unit(self, domestic, january):
        with pytest.raises(TariffMisconfigured, match="charges per"):
            DomesticTariff().charges_for(Quantity(Decimal(5), Unit.KVA),
                                         january, domestic)

    def test_domestic_applies_the_lifeline_band(self, domestic, january):
        charges = DomesticTariff().charges_for(Quantity.kwh(230), january,
                                               domestic)
        energy = [c for c in charges if c.basis is ChargeBasis.ENERGY]
        assert len(energy) == 3
        assert energy[0].amount == Money(3_750)

    def test_commercial_is_flat_rated(self, commercial, january):
        charges = CommercialTariff().charges_for(Quantity.kwh(1_000), january,
                                                 commercial)
        energy = [c for c in charges if c.basis is ChargeBasis.ENERGY]
        assert len(energy) == 1

    def test_industrial_adds_a_demand_charge(self, industrial, january):
        charges = IndustrialTariff().charges_for(Quantity.kwh(42_000), january,
                                                 industrial)
        assert any(c.basis is ChargeBasis.DEMAND for c in charges)

    def test_the_power_factor_penalty_applies_below_the_threshold(self):
        tariff = IndustrialTariff()
        assert tariff.power_factor_penalty(Money(1_000_000),
                                           Decimal("0.95")) is None
        penalty = tariff.power_factor_penalty(Money(1_000_000), Decimal("0.82"))
        assert penalty is not None and penalty.amount.is_positive()

    def test_an_unphysical_power_factor_is_rejected(self):
        with pytest.raises(TariffMisconfigured, match="not physical"):
            IndustrialTariff().power_factor_penalty(Money(1_000), Decimal("1.4"))

    def test_prepaid_has_no_standing_charge(self, prepaid, january):
        charges = PrepaidTariff().charges_for(Quantity.kwh(60), january, prepaid)
        assert not any(c.basis is ChargeBasis.FIXED for c in charges)

    def test_prepaid_converts_a_payment_into_units(self):
        units = PrepaidTariff(vend_rate="800").units_for(Money(80_000))
        assert units == Quantity(Decimal(100), Unit.KWH)

    def test_prepaid_refuses_a_non_positive_vend(self):
        with pytest.raises(TariffMisconfigured, match="positive amount"):
            PrepaidTariff().units_for(Money.zero())

    def test_arrears_recovery_must_be_a_proportion(self):
        with pytest.raises(TariffMisconfigured, match="proportion"):
            PrepaidTariff(arrears_recovery="1.5")

    def test_every_tariff_describes_itself(self):
        for tariff in standard_book():
            assert tariff.describe()


class TestLevies:
    def _bill(self):
        bill = Bill("AB-000001",
                    BillingPeriod(date(2026, 1, 1), date(2026, 1, 31)))
        bill.add(Charge.metered("EN", "Energy", Rate.per_kwh("250"),
                                Quantity.kwh(1_000)))
        bill.add(Charge.flat("SC", "Service charge", Money(10_000), days=31))
        return bill

    def test_the_rural_levy_excludes_the_standing_charge(self):
        bill = self._bill()
        charge = RuralElectrificationLevy().charge_for(bill)
        assert charge.basis_amount == Money(250_000)

    def test_vat_includes_everything_before_it(self):
        bill = self._bill()
        cascade = statutory_cascade()
        cascade.apply(bill)
        vat = bill.find("VAT")
        assert vat.basis_amount == Money(272_500)   # energy + service + levy

    def test_the_cascade_order_changes_the_bill(self):
        """Reordering is a change a test can see, not an accident of code."""
        straight = self._bill()
        statutory_cascade().apply(straight)
        reversed_order = self._bill()
        LevyCascade([ValueAddedTax(), RuralElectrificationLevy()]).apply(
            reversed_order)
        assert straight.total != reversed_order.total

    def test_a_zero_rate_levy_raises_no_charge(self):
        bill = self._bill()
        assert ExciseDuty("0.0").charge_for(bill) is None

    def test_a_levy_on_an_empty_bill_raises_nothing(self):
        empty = Bill("AB-000001",
                     BillingPeriod(date(2026, 1, 1), date(2026, 1, 31)))
        assert ValueAddedTax().charge_for(empty) is None

    def test_a_negative_levy_is_rejected(self):
        with pytest.raises(TariffMisconfigured, match="cannot be negative"):
            ValueAddedTax("-0.1")

    def test_a_rate_above_one_is_rejected(self):
        with pytest.raises(TariffMisconfigured, match="multiplier"):
            ValueAddedTax("1.8")

    def test_duplicate_codes_are_rejected(self):
        with pytest.raises(TariffMisconfigured, match="duplicate"):
            LevyCascade([ValueAddedTax(), ValueAddedTax()])

    def test_arrears_recovery_is_spread_over_instalments(self):
        bill = self._bill()
        charge = ArrearsRecovery(Money(30_000), instalments=3).charge_for(bill)
        assert charge.amount == Money(10_000)

    def test_arrears_recovery_is_not_taxed(self):
        bill = self._bill()
        cascade = statutory_cascade().with_arrears(Money(30_000))
        cascade.apply(bill)
        assert bill.find("ARR").basis is ChargeBasis.ADJUSTMENT

    def test_with_arrears_leaves_the_original_cascade_alone(self):
        cascade = statutory_cascade()
        before = len(cascade)
        cascade.with_arrears(Money(30_000))
        assert len(cascade) == before

    def test_no_arrears_returns_the_same_cascade(self):
        cascade = statutory_cascade()
        assert cascade.with_arrears(Money.zero()) is cascade


class TestBillingRun:
    def test_bills_every_metered_account(self, book, january):
        result = BillingRun().run(book, january)
        assert result.billed == 3
        assert result.skipped_prepaid == 1

    def test_every_bill_balances(self, book, january):
        assert BillingRun().run(book, january).all_bills_balance()

    def test_an_unread_meter_goes_to_the_exception_register(self, book, january):
        book.add(Customer("ZZ-000009", "Never Read", CustomerClass.DOMESTIC,
                          Meter("ZZ00009")))
        result = BillingRun().run(book, january)
        assert "ZZ-000009" in result.exceptions.accounts
        assert result.billed == 3        # the rest were still billed

    def test_one_bad_account_does_not_stop_the_run(self, book, january):
        for i in range(5):
            book.add(Customer(f"ZY-00000{i}", f"Unread {i}",
                              CustomerClass.DOMESTIC, Meter(f"ZY0000{i}")))
        result = BillingRun().run(book, january)
        assert len(result.exceptions) == 5
        assert result.billed == 3

    def test_the_run_reports_revenue_and_units(self, book, january):
        result = BillingRun().run(book, january)
        assert result.revenue.is_positive()
        assert result.units_billed.value > 0

    def test_arrears_are_applied_to_the_named_account(self, book, january):
        result = BillingRun().run(book, january,
                                  arrears={"AB-000001": Money(30_000)})
        bill = next(b for b in result.bills if b.account_no == "AB-000001")
        assert bill.find("ARR") is not None

    def test_revenue_by_class_covers_the_run(self, book, january):
        result = BillingRun().run(book, january)
        assert sum(result.revenue_by_class(book).values()) == pytest.approx(
            float(result.revenue.amount))

    def test_a_tariff_revision_can_be_compared(self, book, january):
        """Two runs over one book is the comparison a regulator asks for."""
        standard = BillingRun().run(book, january)
        revised = BillingRun(tariffs=TariffBook([
            DomesticTariff(standard_rate="900.00"), CommercialTariff(),
            IndustrialTariff(), PrepaidTariff()])).run(book, january)
        assert revised.revenue > standard.revenue

    def test_frame_has_a_row_per_bill(self, book, january):
        result = BillingRun().run(book, january)
        assert len(result.to_frame(book)) == result.billed


class TestInvariants:
    """The two properties the billing engine must never violate."""

    @settings(max_examples=80, deadline=None,
              suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(consumptions)
    def test_a_bills_items_always_sum_to_its_total(self, units):
        period = BillingPeriod(date(2026, 1, 1), date(2026, 1, 31))
        customer = Customer("AB-000001", "Test", CustomerClass.DOMESTIC,
                            Meter("DM00001"))
        bill = Bill(customer.account_no, period)
        bill.extend(DomesticTariff().charges_for(Quantity.kwh(units), period,
                                                 customer))
        statutory_cascade().apply(bill)
        assert bill.items_sum_to_total()
        assert total(c.amount for c in bill) == bill.current_total

    @settings(max_examples=80, deadline=None)
    @given(consumptions)
    def test_no_tariff_ever_produces_a_negative_charge(self, units):
        period = BillingPeriod(date(2026, 1, 1), date(2026, 1, 31))
        cases = [
            (DomesticTariff(), Customer("AB-000001", "D",
                                        CustomerClass.DOMESTIC,
                                        Meter("DM00001"))),
            (CommercialTariff(), Customer("AB-000002", "C",
                                          CustomerClass.COMMERCIAL,
                                          Meter("CM00002"))),
            (PrepaidTariff(), Customer("AB-000004", "P",
                                       CustomerClass.PREPAID,
                                       Meter("PP00004"))),
        ]
        for tariff, customer in cases:
            for charge in tariff.charges_for(Quantity.kwh(units), period,
                                             customer):
                assert charge.amount.amount >= 0

    @settings(max_examples=60, deadline=None)
    @given(consumptions)
    def test_the_band_split_conserves_consumption(self, units):
        schedule = DomesticTariff().schedule
        split = schedule.split(Quantity.kwh(units))
        assert sum((q for _, q in split), Quantity.zero(Unit.KWH)) \
               == Quantity.kwh(units)

    @settings(max_examples=60, deadline=None)
    @given(consumptions)
    def test_more_consumption_never_costs_less(self, units):
        """A stepped tariff must still be monotonic in consumption."""
        schedule = DomesticTariff().schedule
        lower = total(c.amount for c in schedule.charges(Quantity.kwh(units)))
        higher = total(c.amount
                       for c in schedule.charges(Quantity.kwh(units + 1)))
        assert higher >= lower
