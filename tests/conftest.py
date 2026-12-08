"""Shared fixtures.

The generated book is session-scoped because building it and deriving every
consumption history from the readings is the expensive part of the suite.
Nothing mutates it: a billing run reads the registers and produces new bills,
and a screen reads the panel and produces a new queue.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from ubill.domain import (BillingPeriod, Customer, CustomerBook, CustomerClass,
                          Meter, MeterReading, ReadingRegister)
from ubill.generator import SyntheticUtility
from ubill.units import Quantity, Unit

JANUARY = BillingPeriod(date(2026, 1, 1), date(2026, 1, 31))

FEBRUARY = BillingPeriod(date(2026, 2, 1), date(2026, 2, 28))


@pytest.fixture(scope="session")
def dataset():
    """A generated book with known tampering, readings and periods."""
    return SyntheticUtility(seed=7, accounts=200, months=30).generate()


@pytest.fixture(scope="session")
def panel(dataset):
    """Consumption histories derived from the generated readings."""
    return dataset.panel()


@pytest.fixture
def january():
    return JANUARY


@pytest.fixture
def meter():
    return Meter("DM00001", digits=5)


@pytest.fixture
def domestic(meter):
    return Customer("AB-000001", "Nakato Grace", CustomerClass.DOMESTIC, meter)


@pytest.fixture
def commercial():
    return Customer("AB-000002", "Kireka Hardware", CustomerClass.COMMERCIAL,
                    Meter("CM00002"), feeder="F-02")


@pytest.fixture
def industrial():
    return Customer("AB-000003", "Kiboko Mills", CustomerClass.INDUSTRIAL,
                    Meter("IN00003", digits=6, multiplier=10),
                    contracted_demand=Quantity(Decimal(500), Unit.KVA))


@pytest.fixture
def prepaid():
    return Customer("AB-000004", "Opio Patrick", CustomerClass.PREPAID,
                    Meter("PP00004"))


@pytest.fixture
def register(meter):
    """A register with two readings a month apart: 230 units consumed."""
    return ReadingRegister(meter, [
        MeterReading(meter.serial, date(2025, 12, 31), Decimal(1_200)),
        MeterReading(meter.serial, date(2026, 1, 31), Decimal(1_430)),
    ])


@pytest.fixture
def book(domestic, commercial, industrial, prepaid):
    """A four-account book with readings posted for the metered accounts."""
    book = CustomerBook([domestic, commercial, industrial, prepaid])
    readings = {
        "AB-000001": ("DM00001", 1_200, 1_430),
        "AB-000002": ("CM00002", 8_000, 9_900),
        "AB-000003": ("IN00003", 40_000, 44_200),
        "AB-000004": ("PP00004", 500, 560),
    }
    for account_no, (serial, opening, closing) in readings.items():
        book.post_reading(account_no, MeterReading(
            serial, date(2025, 12, 31), Decimal(opening)))
        book.post_reading(account_no, MeterReading(
            serial, date(2026, 1, 31), Decimal(closing)))
    return book
