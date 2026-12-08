"""ubill: tariff-driven utility billing and consumption anomaly detection.

The package is in two halves that share a domain model.

``units``, ``money``, ``errors``, ``domain``
    Quantities with units, exact currency, the exception hierarchy, and the
    customers, meters and readings the rest is built on.
``charges``, ``tariffs``, ``levies``, ``billing``
    The billing engine. A bill is composed of charges, each recording the
    basis it was levied on; four tariff structures implement one contract;
    statutory levies are applied in a declared order, each on its own base.
``history``, ``detectors``, ``revenue``
    Revenue protection. Five detectors behind one contract, fused into a
    ranked inspection queue ordered by the revenue at stake.
``generator``, ``evaluation``
    A book with known tampering in it, and the measurement of what was found.
"""
from __future__ import annotations

from .billing import BillingRun, BillingRunResult
from .charges import Bill, Charge, ChargeBasis
from .domain import (BillingPeriod, Customer, CustomerBook, CustomerClass,
                     Meter, MeterReading, ReadingRegister)
from .errors import BillingError, ExceptionRegister
from .history import ConsumptionHistory, ConsumptionPanel
from .levies import LevyCascade, statutory_cascade
from .money import Money, Rate
from .revenue import InspectionQueue, Investigation, RevenueProtectionEngine
from .tariffs import TariffBook, standard_book
from .units import Quantity, Unit

__version__ = "1.0.0"

__all__ = [
    "Quantity", "Unit", "Money", "Rate", "Customer", "CustomerBook",
    "CustomerClass", "Meter", "MeterReading", "ReadingRegister",
    "BillingPeriod", "Bill", "Charge", "ChargeBasis", "TariffBook",
    "standard_book", "LevyCascade", "statutory_cascade", "BillingRun",
    "BillingRunResult", "ConsumptionHistory", "ConsumptionPanel",
    "RevenueProtectionEngine", "InspectionQueue", "Investigation",
    "BillingError", "ExceptionRegister", "__version__",
]
