"""Customers, meters and the register that turns readings into consumption.

The rollover tests are the ones that matter. A register that wraps and a
register that has been wound back look alike at a glance and must not be
treated alike, because the second is the behaviour the revenue protection
half of the system exists to find.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest

from ubill.domain import (BillingPeriod, Customer, CustomerBook, CustomerClass,
                          Consumption, Meter, MeterReading, ReadingRegister,
                          ReadingSource)
from ubill.errors import (ImplausibleConsumption, MeterNotRead,
                          ReadingOutOfSequence, ReadingWentBackwards)
from ubill.units import Quantity, Unit


class TestBillingPeriod:
    def test_days_are_inclusive_of_both_ends(self, january):
        assert january.days == 31

    def test_rejects_a_period_that_ends_before_it_starts(self):
        with pytest.raises(ValueError, match="ends"):
            BillingPeriod(date(2026, 2, 1), date(2026, 1, 1))

    def test_contains(self, january):
        assert january.contains(date(2026, 1, 15))
        assert not january.contains(date(2026, 2, 1))

    def test_next_period_follows_on(self, january):
        assert january.next_period().start == date(2026, 2, 1)

    def test_day_quantity_is_in_days(self, january):
        assert january.day_quantity == Quantity(Decimal(31), Unit.DAY)


class TestMeter:
    def test_rejects_a_bad_serial(self):
        with pytest.raises(ValueError, match="not a valid meter serial"):
            Meter("ab-1")

    def test_rejects_an_impossible_digit_count(self):
        with pytest.raises(ValueError, match="four and eight digits"):
            Meter("AB12345", digits=2)

    def test_rejects_a_multiplier_below_one(self):
        with pytest.raises(ValueError, match="at least one"):
            Meter("AB12345", multiplier=0)

    def test_rejects_a_unit_a_meter_cannot_record(self):
        with pytest.raises(ValueError, match="not something a meter records"):
            Meter("AB12345", unit=Unit.DAY)

    @pytest.mark.parametrize("digits,expected", [(4, 10_000), (5, 100_000),
                                                 (6, 1_000_000)])
    def test_rollover_point_follows_the_digits(self, digits, expected):
        assert Meter("AB12345", digits=digits).rollover_at == Decimal(expected)


class TestReadingRegister:
    def test_consumption_is_the_difference(self, register, january):
        assert register.consumption(january).quantity == Quantity.kwh(230)

    def test_readings_are_sorted_on_insertion(self, meter):
        register = ReadingRegister(meter)
        register.add(MeterReading(meter.serial, date(2026, 2, 28), Decimal(300)))
        register.add(MeterReading(meter.serial, date(2026, 1, 31), Decimal(200)))
        assert [r.read_on for r in register] == sorted(r.read_on
                                                       for r in register)

    def test_a_reading_for_another_meter_is_rejected(self, register):
        with pytest.raises(ValueError, match="is for meter"):
            register.add(MeterReading("ZZ99999", date(2026, 3, 1), Decimal(1)))

    def test_two_readings_on_one_day_are_rejected(self, register, meter):
        with pytest.raises(ReadingOutOfSequence, match="already held"):
            register.add(MeterReading(meter.serial, date(2026, 1, 31),
                                      Decimal(1_500)))

    def test_a_genuine_rollover_is_handled(self, meter):
        """99,500 to 300 on a five-digit meter is 800 units, not an error."""
        register = ReadingRegister(meter, [
            MeterReading(meter.serial, date(2025, 12, 31), Decimal(99_500)),
            MeterReading(meter.serial, date(2026, 1, 31), Decimal(300)),
        ])
        consumption = register.consumption(
            BillingPeriod(date(2026, 1, 1), date(2026, 1, 31)))
        assert consumption.quantity == Quantity.kwh(800)
        assert consumption.rolled_over

    def test_a_register_wound_back_is_not_a_rollover(self, meter):
        """50,000 to 0 would imply 50,000 units, which is not credible."""
        register = ReadingRegister(meter, [
            MeterReading(meter.serial, date(2025, 12, 31), Decimal(50_000)),
            MeterReading(meter.serial, date(2026, 1, 31), Decimal(0)),
        ])
        with pytest.raises(ReadingWentBackwards, match="too much to be credible"):
            register.consumption(BillingPeriod(date(2026, 1, 1),
                                               date(2026, 1, 31)))

    def test_rollover_respects_the_meter_multiplier(self):
        meter = Meter("IN00003", digits=5, multiplier=10)
        register = ReadingRegister(meter, [
            MeterReading(meter.serial, date(2025, 12, 31), Decimal(99_900)),
            MeterReading(meter.serial, date(2026, 1, 31), Decimal(100)),
        ])
        consumption = register.consumption(
            BillingPeriod(date(2026, 1, 1), date(2026, 1, 31)))
        assert consumption.quantity == Quantity.kwh(2_000)

    def test_a_period_with_no_closing_reading_raises(self, register):
        with pytest.raises(MeterNotRead, match="no pair of readings"):
            register.consumption(BillingPeriod(date(2026, 3, 1),
                                               date(2026, 3, 31)))

    def test_a_meter_not_read_is_survivable(self):
        assert MeterNotRead("x").survivable

    def test_a_run_level_defect_is_not_survivable(self):
        from ubill.errors import RegisterDefect
        assert not RegisterDefect("x").survivable

    def test_implausible_consumption_is_rejected(self, meter):
        register = ReadingRegister(meter, [
            MeterReading(meter.serial, date(2025, 12, 31), Decimal(0)),
            MeterReading(meter.serial, date(2026, 1, 31), Decimal(90_000)),
        ])
        with pytest.raises(ImplausibleConsumption, match="plausible maximum"):
            register.consumption(
                BillingPeriod(date(2026, 1, 1), date(2026, 1, 31)),
                plausible_daily_maximum=Quantity.kwh(120))

    def test_an_estimated_reading_marks_the_consumption(self, meter):
        register = ReadingRegister(meter, [
            MeterReading(meter.serial, date(2025, 12, 31), Decimal(100)),
            MeterReading(meter.serial, date(2026, 1, 31), Decimal(300),
                         source=ReadingSource.ESTIMATE),
        ])
        consumption = register.consumption(
            BillingPeriod(date(2026, 1, 1), date(2026, 1, 31)))
        assert consumption.estimated

    def test_a_missed_read_spans_two_periods(self, meter):
        """The register must cope with a two-month gap, not fail on it."""
        register = ReadingRegister(meter, [
            MeterReading(meter.serial, date(2025, 12, 31), Decimal(1_000)),
            MeterReading(meter.serial, date(2026, 2, 28), Decimal(1_460)),
        ])
        consumption = register.consumption(
            BillingPeriod(date(2026, 2, 1), date(2026, 2, 28)))
        assert consumption.quantity == Quantity.kwh(460)
        assert consumption.period.days == 60   # 31 Dec to 28 Feb inclusive

    def test_history_skips_periods_it_cannot_cover(self, register):
        periods = [BillingPeriod(date(2026, m, 1),
                                 date(2026, m, 31)) for m in (1, 3, 5)]
        assert len(register.history(periods)) == 1

    def test_daily_average_uses_the_actual_span(self, register, january):
        consumption = register.consumption(january)
        assert consumption.daily_average.value == pytest.approx(
            Decimal(230) / consumption.period.days)


class TestCustomer:
    def test_rejects_a_bad_account_number(self, meter):
        with pytest.raises(ValueError, match="not an account number"):
            Customer("1234", "A", CustomerClass.DOMESTIC, meter)

    def test_rejects_a_blank_name(self, meter):
        with pytest.raises(ValueError, match="must have a name"):
            Customer("AB-000001", "  ", CustomerClass.DOMESTIC, meter)

    def test_an_industrial_supply_needs_a_contracted_demand(self):
        with pytest.raises(ValueError, match="contracted demand"):
            Customer("AB-000001", "Mills", CustomerClass.INDUSTRIAL,
                     Meter("IN00001"))

    def test_contracted_demand_must_be_in_kva(self):
        with pytest.raises(ValueError, match="measured in kVA"):
            Customer("AB-000001", "Mills", CustomerClass.INDUSTRIAL,
                     Meter("IN00001"), contracted_demand=Quantity.kwh(500))

    def test_prepaid_is_not_billed_monthly(self, prepaid):
        assert prepaid.is_prepaid
        assert not prepaid.customer_class.is_metered_monthly

    def test_is_frozen(self, domestic):
        with pytest.raises(Exception):
            domestic.name = "someone else"


class TestCustomerBook:
    def test_duplicate_accounts_are_rejected(self, book, domestic):
        with pytest.raises(ValueError, match="already on the book"):
            book.add(domestic)

    def test_unknown_account_raises(self, book):
        with pytest.raises(KeyError, match="no account"):
            book.get("ZZ-999999")

    def test_a_register_is_created_per_account(self, book):
        assert len(book.register_for("AB-000001")) == 2

    def test_of_class_filters(self, book):
        assert len(book.of_class(CustomerClass.DOMESTIC)) == 1

    def test_class_counts_cover_the_book(self, book):
        assert sum(book.class_counts().values()) == len(book)

    def test_membership(self, book):
        assert "AB-000001" in book and "ZZ-999999" not in book
