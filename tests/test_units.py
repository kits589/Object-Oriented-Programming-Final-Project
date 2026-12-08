"""Quantities, rates and money: exactness, and refusing to mix units."""
from __future__ import annotations

from decimal import Decimal

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from ubill.money import CURRENCY, Money, Rate, apportion, total
from ubill.units import Quantity, Unit, UnitMismatch

amounts = st.integers(min_value=0, max_value=10 ** 10)

weights = st.lists(st.integers(min_value=0, max_value=500), min_size=1,
                   max_size=10)


class TestQuantity:
    def test_refuses_float(self):
        with pytest.raises(TypeError, match="refuses float"):
            Quantity(1.5, Unit.KWH)

    def test_refuses_negative(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            Quantity(Decimal(-1), Unit.KWH)

    def test_refuses_nonsense(self):
        with pytest.raises(ValueError):
            Quantity("many", Unit.KWH)

    def test_accepts_int_str_and_decimal(self):
        assert Quantity(5, Unit.KWH) == Quantity("5", Unit.KWH) \
               == Quantity(Decimal(5), Unit.KWH)

    def test_adds_within_a_unit(self):
        assert Quantity.kwh(10) + Quantity.kwh(5) == Quantity.kwh(15)

    def test_refuses_to_add_across_units(self):
        with pytest.raises(UnitMismatch, match="cannot add"):
            Quantity.kwh(10) + Quantity(Decimal(5), Unit.KVA)

    def test_subtraction_clamps_at_zero(self):
        """Two readings can only differ by a non-negative consumption."""
        assert Quantity.kwh(5) - Quantity.kwh(9) == Quantity.kwh(0)

    def test_scales_by_a_decimal(self):
        assert Quantity.kwh(10) * Decimal(3) == Quantity.kwh(30)

    def test_refuses_to_scale_by_a_float(self):
        with pytest.raises(TypeError):
            Quantity.kwh(10) * 1.5

    def test_division_by_zero_raises(self):
        with pytest.raises(ZeroDivisionError):
            Quantity.kwh(10) / 0

    def test_clipping(self):
        assert Quantity.kwh(230).clipped_to(Quantity.kwh(80)) == Quantity.kwh(80)
        assert Quantity.kwh(40).clipped_to(Quantity.kwh(80)) == Quantity.kwh(40)

    def test_comparison_requires_one_unit(self):
        with pytest.raises(UnitMismatch):
            Quantity.kwh(1) < Quantity(Decimal(1), Unit.KVA)

    def test_ordering(self):
        assert Quantity.kwh(1) < Quantity.kwh(2) <= Quantity.kwh(2)

    def test_sum_starts_from_int_zero(self):
        assert sum([Quantity.kwh(2), Quantity.kwh(3)]) == Quantity.kwh(5)

    def test_zero_is_falsy(self):
        assert not Quantity.zero(Unit.KWH)
        assert Quantity.kwh(1)

    def test_renders_its_unit(self):
        assert "kWh" in str(Quantity.kwh(5))
        assert str(Quantity(Decimal(3), Unit.CUBIC_METRE)).endswith("m³")

    def test_formats_with_alignment(self):
        assert f"{Quantity.kwh(5):>14}".startswith(" ")

    def test_metered_units(self):
        assert Unit.KWH.is_metered and not Unit.DAY.is_metered


class TestMoney:
    def test_refuses_float(self):
        with pytest.raises(TypeError, match="refuses float"):
            Money(1.5)

    def test_quantises_to_whole_shillings(self):
        assert Money("1500.6").amount == Decimal(1501)
        assert str(Money(1500)) == f"{CURRENCY} 1,500"

    def test_parses_an_export_format(self):
        assert Money.parse("UGX 1,250,000").amount == Decimal(1_250_000)

    def test_parse_rejects_empty(self):
        with pytest.raises(ValueError):
            Money.parse(" UGX ")

    def test_arithmetic(self):
        assert Money(300) + Money(200) == Money(500)
        assert Money(300) - Money(200) == Money(100)
        assert Money(100) * Decimal("1.5") == Money(150)

    def test_refuses_to_multiply_by_a_float(self):
        with pytest.raises(TypeError):
            Money(100) * 1.5

    def test_total_of_nothing_is_zero(self):
        assert total([]) == Money.zero()

    def test_ordering_is_derived_from_the_amount(self):
        assert Money(100) < Money(200)
        assert max(Money(100), Money(900)) == Money(900)

    def test_share_of_zero_raises(self):
        with pytest.raises(ZeroDivisionError):
            Money(5).share_of(Money.zero())

    def test_formats_with_alignment(self):
        assert f"{Money(1500):>18}".startswith(" ")

    def test_is_immutable(self):
        amount = Money(10)
        with pytest.raises(Exception):
            amount.amount = Decimal(20)


class TestRate:
    def test_refuses_float(self):
        with pytest.raises(TypeError, match="refuses float"):
            Rate(1.5, Unit.KWH)

    def test_refuses_negative(self):
        with pytest.raises(ValueError, match="cannot be negative"):
            Rate(Decimal(-1), Unit.KWH)

    def test_striking_a_charge_rounds_once(self):
        assert Rate.per_kwh("250.60") * Quantity.kwh(250) == Money(62_650)

    def test_keeps_published_precision_until_struck(self):
        rate = Rate.per_kwh("250.607")
        assert rate.value == Decimal("250.607")
        assert (rate * Quantity.kwh(1)).amount == Decimal(251)

    def test_refuses_the_wrong_unit(self):
        with pytest.raises(UnitMismatch, match="cannot charge"):
            Rate.per_kwh("250") * Quantity(Decimal(5), Unit.KVA)

    def test_multiplication_commutes(self):
        rate, quantity = Rate.per_kwh("100"), Quantity.kwh(3)
        assert rate * quantity == quantity * rate

    def test_scaling_keeps_the_unit(self):
        scaled = Rate.per_kwh("100").scaled(Decimal("1.1"))
        assert scaled.unit is Unit.KWH and scaled.value == Decimal("110.0")


class TestProperties:
    @given(amounts, amounts)
    def test_money_addition_is_commutative(self, left, right):
        assert Money(left) + Money(right) == Money(right) + Money(left)

    @given(amounts, weights)
    def test_apportioning_conserves_the_total(self, amount, parts):
        assume(sum(parts) > 0)
        assert total(apportion(Money(amount), parts)) == Money(amount)

    @given(amounts, weights)
    def test_apportioning_returns_one_share_per_weight(self, amount, parts):
        assume(sum(parts) > 0)
        assert len(apportion(Money(amount), parts)) == len(parts)

    @settings(max_examples=60)
    @given(st.integers(min_value=0, max_value=10 ** 6),
           st.decimals(min_value=Decimal("0.01"), max_value=Decimal("5000"),
                       places=2))
    def test_a_rate_never_yields_a_negative_charge(self, units, rate_value):
        charge = Rate(rate_value, Unit.KWH) * Quantity.kwh(units)
        assert charge.amount >= 0

    @given(st.lists(amounts, min_size=1, max_size=30))
    def test_total_matches_a_decimal_sum(self, values):
        assert total([Money(v) for v in values]).amount == sum(
            Decimal(v) for v in values)

    def test_apportioning_rejects_empty_weights(self):
        with pytest.raises(ValueError):
            apportion(Money(100), [])

    def test_apportioning_rejects_all_zero_weights(self):
        with pytest.raises(ValueError):
            apportion(Money(100), [0, 0])
